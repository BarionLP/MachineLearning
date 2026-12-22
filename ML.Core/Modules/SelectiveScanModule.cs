using System.Numerics.Tensors;
using ML.Core.Attributes;
using ML.Core.Modules.Initialization;

namespace ML.Core.Modules;

/// <summary>
/// SISO state space scan with exponential-trapezoidal discretization and a complex state (Mamba-3 SISO).<br/>
/// Each input row is one token laid out as [x (HeadCount * HeadSize) | B (StateSize) | C (StateSize) | dt (HeadCount) | l (HeadCount) | theta (StateSize / 2)].<br/>
/// Each output row is y (HeadCount * HeadSize).
/// </summary>
/// <remarks>
/// mixes information across tokens (like attention in an transformer)<br/>
/// the complex state is computed with the RoPE trick: the state pairs (i, i + StateSize / 2) rotate by delta_t * theta_t[i] each token, which is the same as rotating B and C back by the accumulated angle
/// </remarks>
[GeneratedModule]
public sealed partial class SelectiveScanModule(int headSize, int stateSize, Vector logA, Vector deltaBias, Vector skip) : IHiddenModule<Shape2D>
{
    [Weights] public Vector LogA { get; } = logA;
    [Weights] public Vector DeltaBias { get; } = deltaBias;
    [Weights] public Vector Skip { get; } = skip;

    public int HeadCount => LogA.Shape.Length;
    public int HeadSize { get; } = headSize;
    public int StateSize { get; } = stateSize % 2 is 0 ? stateSize : throw new ArgumentException("the state size has to be even", nameof(stateSize));
    public int PairCount => StateSize / 2;

    public int InputColumnCount => HeadCount * HeadSize + 2 * StateSize + 2 * HeadCount + PairCount;
    public int OutputColumnCount => HeadCount * HeadSize;

    public Range X(int head) => (head * HeadSize)..((head + 1) * HeadSize);
    public Range B => OutputColumnCount..(OutputColumnCount + StateSize);
    public Range C => B.End..(B.End.Value + StateSize);
    public Range DeltaInput => C.End..(C.End.Value + HeadCount);
    public Range LambdaInput => DeltaInput.End..(DeltaInput.End.Value + HeadCount);
    public Range ThetaInput => LambdaInput.End..InputColumnCount;
    public Range State(int head) => (head * HeadSize * StateSize)..((head + 1) * HeadSize * StateSize);
    public Range Rotated(int head) => (head * StateSize)..((head + 1) * StateSize);
    public Range Phase(int head) => (head * PairCount)..((head + 1) * PairCount);

    public SelectiveScanModule(Arena arena, int headCount, int headSize, int stateSize) : this(
        headSize,
        stateSize,
        arena.AllocateVector<Weight>(headCount),
        arena.AllocateVector<Weight>(headCount),
        arena.AllocateVector<Weight>(headCount)
    )
    { }

    // foreach token t
    // foreach head
    // foreach p
    // A = -exp(logA)
    // delta_t = softplus(dt_t + deltaBias)
    // lambda_t = sigmoid(l_t)
    // phase_t = phase_(t-1) + delta_t * theta_t
    // rB_t = rotate(B_t, -phase_t), rC_t = rotate(C_t, -phase_t)
    // alpha_t = exp(delta_t * A)
    // beta_t = (1 - lambda_t) * delta_t * alpha_t
    // gamma_t = lambda_t * delta_t
    // h_t = alpha_t * h_(t-1) + beta_t * x_(t-1) ⊗ rB_(t-1) + gamma_t * x_t ⊗ rB_t
    // y_t = h_t * rC_t + skip * x_t

    // backwards in reverse time, d_h_t carries the gradient of all later outputs
    // d_h_t = d_y_t ⊗ rC_t + alpha_(t+1) * d_h_(t+1)
    // d_rC_t = h_t^T * d_y_t
    // d_skip += d_y_t · x_t
    // d_x_t += skip * d_y_t + gamma_t * d_h_t * rB_t
    // d_x_(t-1) += beta_t * d_h_t * rB_(t-1)
    // d_rB_t += gamma_t * d_h_t^T * x_t
    // d_rB_(t-1) += beta_t * d_h_t^T * x_(t-1)
    // d_gamma_t = x_t · (d_h_t * rB_t)
    // d_beta_t = x_(t-1) · (d_h_t * rB_(t-1))
    // d_alpha_t = sum(d_h_t ⊙ h_(t-1)) + d_beta_t * (1 - lambda_t) * delta_t
    // d_B_t = sum over heads of rotate(d_rB_t, phase_t), same for C
    // d_phase_t = sum over pairs of d_r_u * r_v - d_r_v * r_u for rB and rC
    // d_(delta_t * theta_t) = sum over s >= t of d_phase_s
    // d_delta_t = d_gamma_t * lambda_t + d_beta_t * (1 - lambda_t) * alpha_t + d_alpha_t * alpha_t * A + d_(delta_t * theta_t) · theta_t
    // d_theta_t = sum over heads of d_(delta_t * theta_t) * delta_t
    // d_lambda_t = d_gamma_t * delta_t - d_beta_t * delta_t * alpha_t
    // d_l_t = d_lambda_t * lambda_t * (1 - lambda_t)
    // d_dt_t = d_deltaBias += d_delta_t * sigmoid(dt_t + deltaBias)
    // d_logA += d_alpha_t * alpha_t * delta_t * A

    public ReadOnlyMatrix Forward(ReadOnlyMatrix input, Snapshot context)
    {
        Debug.Assert(input.Shape.ColumnCount == InputColumnCount);

        var tokenCount = input.Shape.RowCount;
        var stepSize = context.Arena.AllocateMatrix<Weight>(tokenCount, HeadCount, clear: false);
        var phases = context.Arena.AllocateMatrix<Weight>(tokenCount, HeadCount * PairCount, clear: false);
        var rotatedB = context.Arena.AllocateMatrix<Weight>(tokenCount, HeadCount * StateSize, clear: false);
        var rotatedC = context.Arena.AllocateTensorLike(rotatedB, clear: false);
        var states = context.Arena.AllocateMatrix<Weight>(tokenCount, HeadCount * HeadSize * StateSize, clear: false);
        var output = context.Arena.AllocateMatrix<Weight>(tokenCount, OutputColumnCount, clear: false);

        foreach (var t in ..tokenCount)
        {
            var row = input[t].AsSpan();
            var deltaInput = row[DeltaInput];
            var lambdaInput = row[LambdaInput];
            var theta = row[ThetaInput];

            var hasPrevious = t > 0;
            var previousRow = hasPrevious ? input[t - 1].AsSpan() : default;
            var previousRotatedBRow = hasPrevious ? rotatedB[t - 1].AsSpan() : default;
            var previousPhaseRow = hasPrevious ? phases[t - 1].AsSpan() : default;
            var previousStateRow = hasPrevious ? states[t - 1].AsSpan() : default;

            var stateRow = states[t].AsSpan();
            var outputRow = output[t].AsSpan();

            foreach (var head in ..HeadCount)
            {
                var x = row[X(head)];
                var y = outputRow[X(head)];
                var h = stateRow[State(head)];
                var previousX = hasPrevious ? previousRow[X(head)] : default;
                var previousB = hasPrevious ? previousRotatedBRow[Rotated(head)] : default;
                var previousH = hasPrevious ? previousStateRow[State(head)] : default;

                var decayRate = -Weight.Exp(LogA[head]);
                var stepSize_t = Softplus(deltaInput[head] + DeltaBias[head]);
                stepSize[t][head] = stepSize_t;
                var lambda = Sigmoid(lambdaInput[head]);

                var phase = phases[t].AsSpan()[Phase(head)];
                if (hasPrevious)
                {
                    TensorPrimitives.MultiplyAddEstimate(theta, stepSize_t, previousPhaseRow[Phase(head)], phase);
                }
                else
                {
                    TensorPrimitives.Multiply(theta, stepSize_t, phase);
                }

                var b = rotatedB[t].AsSpan()[Rotated(head)];
                var c = rotatedC[t].AsSpan()[Rotated(head)];
                RotateBack(row[B], phase, b);
                RotateBack(row[C], phase, c);

                var alpha = Weight.Exp(stepSize_t * decayRate);
                var beta = (1 - lambda) * stepSize_t * alpha;
                var gamma = lambda * stepSize_t;
                var skip = Skip[head];

                foreach (var p in ..HeadSize)
                {
                    var stateRange = (p * StateSize)..((p + 1) * StateSize);
                    var hRow = h[stateRange];

                    TensorPrimitives.Multiply(b, gamma * x[p], hRow);
                    if (hasPrevious)
                    {
                        TensorPrimitives.MultiplyAddEstimate(previousB, beta * previousX[p], hRow, hRow);
                        TensorPrimitives.MultiplyAddEstimate(previousH[stateRange], alpha, hRow, hRow);
                    }

                    y[p] = TensorPrimitives.Dot(hRow, c) + skip * x[p];
                }
            }
        }

        context.Input = input;
        context.Delta = stepSize;
        context.Phases = phases;
        context.RotatedB = rotatedB;
        context.RotatedC = rotatedC;
        context.States = states;

        return output;
    }

    public ReadOnlyMatrix Backward(ReadOnlyMatrix outputGradient, Snapshot context, Gradients gradients)
    {
        var input = context.Input;
        var tokenCount = input.Shape.RowCount;
        var inputGradient = context.Arena.AllocateTensorLike(input); // x, B, C and theta gradients accumulate over heads and neighboring tokens
        var rotatedBGradient = context.Arena.AllocateTensorLike(context.RotatedB); // receives gradients from the token itself and the next one
        var rotatedCGradient = context.Arena.AllocateVector<Weight>(StateSize, clear: false).AsSpan();
        var stateGradient = context.Arena.AllocateVector<Weight>(HeadCount * HeadSize * StateSize).AsSpan();
        var phaseGradient = context.Arena.AllocateVector<Weight>(HeadCount * PairCount).AsSpan(); // sum over all later tokens

        for (var t = tokenCount - 1; t >= 0; t--)
        {
            var row = input[t].AsSpan();
            var deltaInput = row[DeltaInput];
            var lambdaInput = row[LambdaInput];
            var theta = row[ThetaInput];

            var gradientRow = inputGradient[t].AsSpan();
            var deltaInputGradient = gradientRow[DeltaInput];
            var lambdaInputGradient = gradientRow[LambdaInput];
            var thetaGradient = gradientRow[ThetaInput];

            var hasPrevious = t > 0;
            var previousRow = hasPrevious ? input[t - 1].AsSpan() : default;
            var previousGradientRow = hasPrevious ? inputGradient[t - 1].AsSpan() : default;
            var previousRotatedBRow = hasPrevious ? context.RotatedB[t - 1].AsSpan() : default;
            var previousRotatedBGradientRow = hasPrevious ? rotatedBGradient[t - 1].AsSpan() : default;
            var previousStateRow = hasPrevious ? context.States[t - 1].AsSpan() : default;

            var outputGradientRow = outputGradient[t].AsSpan();
            var stateRow = context.States[t].AsSpan();

            foreach (var head in ..HeadCount)
            {
                var x = row[X(head)];
                var xGradient = gradientRow[X(head)];
                var dy = outputGradientRow[X(head)];
                var h = stateRow[State(head)];
                var dh = stateGradient[State(head)];
                var b = context.RotatedB[t].AsSpan()[Rotated(head)];
                var c = context.RotatedC[t].AsSpan()[Rotated(head)];
                var bGradient = rotatedBGradient[t].AsSpan()[Rotated(head)];
                var cGradient = rotatedCGradient;
                cGradient.Clear();
                var previousX = hasPrevious ? previousRow[X(head)] : default;
                var previousXGradient = hasPrevious ? previousGradientRow[X(head)] : default;
                var previousB = hasPrevious ? previousRotatedBRow[Rotated(head)] : default;
                var previousBGradient = hasPrevious ? previousRotatedBGradientRow[Rotated(head)] : default;
                var previousH = hasPrevious ? previousStateRow[State(head)] : default;

                var decayRate = -Weight.Exp(LogA[head]);
                var stepSize_t = context.Delta[t][head];
                var lambda = Sigmoid(lambdaInput[head]);
                var alpha = Weight.Exp(stepSize_t * decayRate);
                var beta = (1 - lambda) * stepSize_t * alpha;
                var gamma = lambda * stepSize_t;
                var skip = Skip[head];

                Weight alphaGradient = 0;
                Weight betaGradient = 0;
                Weight gammaGradient = 0;
                Weight skipGradient = 0;

                foreach (var p in ..HeadSize)
                {
                    var stateRange = (p * StateSize)..((p + 1) * StateSize);
                    var dhRow = dh[stateRange];

                    TensorPrimitives.MultiplyAddEstimate(c, dy[p], dhRow, dhRow);
                    TensorPrimitives.MultiplyAddEstimate(h[stateRange], dy[p], cGradient, cGradient);
                    skipGradient += dy[p] * x[p];

                    var dhB = TensorPrimitives.Dot(dhRow, b);
                    xGradient[p] += skip * dy[p] + gamma * dhB;
                    TensorPrimitives.MultiplyAddEstimate(dhRow, gamma * x[p], bGradient, bGradient);
                    gammaGradient += x[p] * dhB;

                    if (hasPrevious)
                    {
                        var dhPreviousB = TensorPrimitives.Dot(dhRow, previousB);
                        previousXGradient[p] += beta * dhPreviousB;
                        TensorPrimitives.MultiplyAddEstimate(dhRow, beta * previousX[p], previousBGradient, previousBGradient);
                        betaGradient += previousX[p] * dhPreviousB;
                        alphaGradient += TensorPrimitives.Dot(dhRow, previousH[stateRange]);
                    }
                }

                // the gradient of rB_t is complete, the next token already added its part
                var phase = context.Phases[t].AsSpan()[Phase(head)];
                var phaseGradientHead = phaseGradient[Phase(head)];
                RotateBackBackward(b, bGradient, phase, gradientRow[B], phaseGradientHead);
                RotateBackBackward(c, cGradient, phase, gradientRow[C], phaseGradientHead);

                // phase_t = phase_(t-1) + delta_t * theta_t, so phaseGradientHead is now the gradient of delta_t * theta_t
                TensorPrimitives.MultiplyAddEstimate(phaseGradientHead, stepSize_t, thetaGradient, thetaGradient);

                alphaGradient += betaGradient * (1 - lambda) * stepSize_t;
                var stepSizeGradient = gammaGradient * lambda + betaGradient * (1 - lambda) * alpha + alphaGradient * alpha * decayRate + TensorPrimitives.Dot(phaseGradientHead, theta);
                var lambdaGradient = (gammaGradient - betaGradient * alpha) * stepSize_t;

                lambdaInputGradient[head] = lambdaGradient * lambda * (1 - lambda);
                var deltaInputGradient_t = stepSizeGradient * Sigmoid(deltaInput[head] + DeltaBias[head]);
                deltaInputGradient[head] = deltaInputGradient_t;
                gradients.DeltaBias[head] += deltaInputGradient_t;
                gradients.LogA[head] += alphaGradient * alpha * stepSize_t * decayRate;
                gradients.Skip[head] += skipGradient;

                TensorPrimitives.Multiply(dh, alpha, dh); // h_(t-1) reaches the loss through alpha_t * h_(t-1)
            }
        }

        return inputGradient;
    }

    /// <summary>
    /// rotates each pair (vector[i], vector[i + n/2]) by -phase[i]
    /// </summary>
    private static void RotateBack(ReadOnlySpan<Weight> vector, ReadOnlySpan<Weight> phase, Span<Weight> destination)
    {
        var pairCount = phase.Length;
        foreach (var i in ..pairCount)
        {
            var (sin, cos) = Weight.SinCos(phase[i]);
            var u = vector[i];
            var v = vector[i + pairCount];
            destination[i] = u * cos + v * sin;
            destination[i + pairCount] = v * cos - u * sin;
        }
    }

    /// <summary>
    /// adds the gradients of <see cref="RotateBack"/> to vectorGradient and phaseGradient
    /// </summary>
    private static void RotateBackBackward(ReadOnlySpan<Weight> rotated, ReadOnlySpan<Weight> rotatedGradient, ReadOnlySpan<Weight> phase, Span<Weight> vectorGradient, Span<Weight> phaseGradient)
    {
        var pairCount = phase.Length;
        foreach (var i in ..pairCount)
        {
            var (sin, cos) = Weight.SinCos(phase[i]);
            var du = rotatedGradient[i];
            var dv = rotatedGradient[i + pairCount];
            vectorGradient[i] += du * cos - dv * sin;
            vectorGradient[i + pairCount] += du * sin + dv * cos;
            phaseGradient[i] += du * rotated[i + pairCount] - dv * rotated[i];
        }
    }

    partial class Snapshot
    {
        public ReadOnlyMatrix Input { get; set; }
        public ReadOnlyMatrix Delta { get; set; }
        public ReadOnlyMatrix Phases { get; set; }
        public ReadOnlyMatrix RotatedB { get; set; }
        public ReadOnlyMatrix RotatedC { get; set; }
        public ReadOnlyMatrix States { get; set; }
    }

    [GeneratedAdam(typeof(SelectiveScanModule))]
    public sealed partial class Adam;

    /// <summary>
    /// Mamba-2 initialization: A uniform in [MinA, MaxA], delta log-uniform in [MinDelta, MaxDelta], skip 1
    /// </summary>
    public sealed class Initializer : IModuleInitializer<SelectiveScanModule>
    {
        public Random Random { get; init; } = Random.Shared;
        public Weight MinA { get; init; } = 1;
        public Weight MaxA { get; init; } = 16;
        public Weight MinDelta { get; init; } = 0.001f;
        public Weight MaxDelta { get; init; } = 0.1f;

        public SelectiveScanModule Init(SelectiveScanModule module)
        {
            foreach (ref var logA in module.LogA.AsSpan())
            {
                logA = Weight.Log(Weight.Lerp(MinA, MaxA, Random.NextBinaryFloat<Weight>()));
            }

            foreach (ref var deltaBias in module.DeltaBias.AsSpan())
            {
                var delta = Weight.Exp(Weight.Lerp(Weight.Log(MinDelta), Weight.Log(MaxDelta), Random.NextBinaryFloat<Weight>()));
                deltaBias = delta + Weight.Log(-Weight.ExpM1(-delta)); // inverse softplus
            }

            module.Skip.AsSpan().Fill(1);
            return module;
        }
    }

    /// <remarks>
    /// stable form of log(1 + e^x)<br/>
    /// derivative is Sigmoid
    /// </remarks>
    public static Weight Softplus(Weight value) => Weight.Max(0, value) + Weight.Log(1 + Weight.Exp(-Weight.Abs(value)));

    private static Weight Sigmoid(Weight value) => 1 / (1 + Weight.Exp(-value));
}
