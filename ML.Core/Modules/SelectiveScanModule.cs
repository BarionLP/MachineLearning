using System.Numerics.Tensors;
using ML.Core.Attributes;
using ML.Core.Modules.Initialization;

namespace ML.Core.Modules;

/// <summary>
/// SISO state space scan with exponential-trapezoidal discretization (Mamba-3 without the complex state).<br/>
/// Each input row is one token laid out as [x (HeadCount * HeadSize) | B (StateSize) | C (StateSize) | dt (HeadCount) | l (HeadCount)].<br/>
/// Each output row is y (HeadCount * HeadSize).
/// </summary>
/// <remarks>
/// mixes information across tokens (like attention in an transformer)
/// </remarks>
[GeneratedModule]
public sealed partial class SelectiveScanModule(int headSize, int stateSize, Vector logA, Vector deltaBias, Vector skip) : IHiddenModule<Shape2D>
{
    [Weights] public Vector LogA { get; } = logA;
    [Weights] public Vector DeltaBias { get; } = deltaBias;
    [Weights] public Vector Skip { get; } = skip;

    public int HeadCount => LogA.Shape.Length;
    public int HeadSize { get; } = headSize;
    public int StateSize { get; } = stateSize;

    public int InputColumnCount => HeadCount * HeadSize + 2 * StateSize + 2 * HeadCount;
    public int OutputColumnCount => HeadCount * HeadSize;

    public Range X(int head) => (head * HeadSize)..((head + 1) * HeadSize);
    public Range B => OutputColumnCount..(OutputColumnCount + StateSize);
    public Range C => B.End..(B.End.Value + StateSize);
    public Range DeltaInput => C.End..(C.End.Value + HeadCount);
    public Range LambdaInput => DeltaInput.End..InputColumnCount;
    public Range State(int head) => (head * HeadSize * StateSize)..((head + 1) * HeadSize * StateSize);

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
    // alpha_t = exp(delta_t * A)
    // beta_t = (1 - lambda_t) * delta_t * alpha_t
    // gamma_t = lambda_t * delta_t
    // h_t = alpha_t * h_(t-1) + beta_t * x_(t-1) ⊗ B_(t-1) + gamma_t * x_t ⊗ B_t
    // y_t = h_t * C_t + skip * x_t

    // backwards in reverse time, d_h_t carries the gradient of all later outputs
    // d_h_t = d_y_t ⊗ C_t + alpha_(t+1) * d_h_(t+1)
    // d_C_t = sum over heads of h_t^T * d_y_t
    // d_skip += d_y_t · x_t
    // d_x_t += skip * d_y_t + gamma_t * d_h_t * B_t
    // d_x_(t-1) += beta_t * d_h_t * B_(t-1)
    // d_B_t += sum over heads of gamma_t * d_h_t^T * x_t
    // d_B_(t-1) += sum over heads of beta_t * d_h_t^T * x_(t-1)
    // d_gamma_t = x_t · (d_h_t * B_t)
    // d_beta_t = x_(t-1) · (d_h_t * B_(t-1))
    // d_alpha_t = sum(d_h_t ⊙ h_(t-1)) + d_beta_t * (1 - lambda_t) * delta_t
    // d_delta_t = d_gamma_t * lambda_t + d_beta_t * (1 - lambda_t) * alpha_t + d_alpha_t * alpha_t * A
    // d_lambda_t = d_gamma_t * delta_t - d_beta_t * delta_t * alpha_t
    // d_l_t = d_lambda_t * lambda_t * (1 - lambda_t)
    // d_dt_t = d_deltaBias += d_delta_t * sigmoid(dt_t + deltaBias)
    // d_logA += d_alpha_t * alpha_t * delta_t * A

    public ReadOnlyMatrix Forward(ReadOnlyMatrix input, Snapshot context)
    {
        Debug.Assert(input.Shape.ColumnCount == InputColumnCount);

        var stepSize = context.Arena.AllocateMatrix<Weight>(input.Shape.RowCount, HeadCount, clear: false);
        var states = context.Arena.AllocateMatrix<Weight>(input.Shape.RowCount, HeadCount * HeadSize * StateSize, clear: false);
        var output = context.Arena.AllocateMatrix<Weight>(input.Shape.RowCount, OutputColumnCount, clear: false);

        foreach (var t in ..input.Shape.RowCount)
        {
            var row = input[t].AsSpan();
            var b = row[B];
            var c = row[C];
            var deltaInput = row[DeltaInput];
            var lambdaInput = row[LambdaInput];

            var hasPrevious = t > 0;
            var previousRow = hasPrevious ? input[t - 1].AsSpan() : default;
            var previousB = hasPrevious ? previousRow[B] : default;
            var previousStateRow = hasPrevious ? states[t - 1].AsSpan() : default;

            var stateRow = states[t].AsSpan();
            var outputRow = output[t].AsSpan();

            foreach (var head in ..HeadCount)
            {
                var x = row[X(head)];
                var y = outputRow[X(head)];
                var h = stateRow[State(head)];
                var previousX = hasPrevious ? previousRow[X(head)] : default;
                var previousH = hasPrevious ? previousStateRow[State(head)] : default;

                var decayRate = -Weight.Exp(LogA[head]);
                var stepSize_t = Softplus(deltaInput[head] + DeltaBias[head]);
                stepSize[t][head] = stepSize_t;
                var lambda = Sigmoid(lambdaInput[head]);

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
        context.States = states;

        return output;
    }

    public ReadOnlyMatrix Backward(ReadOnlyMatrix outputGradient, Snapshot context, Gradients gradients)
    {
        var input = context.Input;
        var inputGradient = context.Arena.AllocateTensorLike(input); // x, B and C gradients accumulate over heads and neighboring tokens
        var stateGradient = context.Arena.AllocateVector<Weight>(HeadCount * HeadSize * StateSize).AsSpan();

        for (var t = input.Shape.RowCount - 1; t >= 0; t--)
        {
            var row = input[t].AsSpan();
            var b = row[B];
            var c = row[C];
            var deltaInput = row[DeltaInput];
            var lambdaInput = row[LambdaInput];

            var gradientRow = inputGradient[t].AsSpan();
            var bGradient = gradientRow[B];
            var cGradient = gradientRow[C];
            var deltaInputGradient = gradientRow[DeltaInput];
            var lambdaInputGradient = gradientRow[LambdaInput];

            var hasPrevious = t > 0;
            var previousRow = hasPrevious ? input[t - 1].AsSpan() : default;
            var previousB = hasPrevious ? previousRow[B] : default;
            var previousGradientRow = hasPrevious ? inputGradient[t - 1].AsSpan() : default;
            var previousBGradient = hasPrevious ? previousGradientRow[B] : default;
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
                var previousX = hasPrevious ? previousRow[X(head)] : default;
                var previousXGradient = hasPrevious ? previousGradientRow[X(head)] : default;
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

                alphaGradient += betaGradient * (1 - lambda) * stepSize_t;
                var stepSizeGradient = gammaGradient * lambda + betaGradient * (1 - lambda) * alpha + alphaGradient * alpha * decayRate;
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

    partial class Snapshot
    {
        public ReadOnlyMatrix Input { get; set; }
        public ReadOnlyMatrix Delta { get; set; }
        public ReadOnlyMatrix States { get; set; }
    }

    [GeneratedAdam(typeof(SelectiveScanModule))]
    public sealed partial class Adam;

    /// <summary>
    /// Mamba-2 initialization: A uniform in [1, 16], delta log-uniform in [MinDelta, MaxDelta], skip 1
    /// </summary>
    public sealed class Initializer : IModuleInitializer<SelectiveScanModule>
    {
        public Random Random { get; init; } = Random.Shared;
        public Weight MinDelta { get; init; } = 0.001f;
        public Weight MaxDelta { get; init; } = 0.1f;

        public SelectiveScanModule Init(SelectiveScanModule module)
        {
            foreach (ref var logA in module.LogA.AsSpan())
            {
                logA = Weight.Log(1 + 15 * Random.NextBinaryFloat<Weight>());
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
    private static Weight Sigmoid(Weight value) => 1 / (1 + Weight.Exp(-value));

    public static Weight Softplus(Weight value) => Weight.Max(0, value) + Weight.Log(1 + Weight.Exp(-Weight.Abs(value)));
}
