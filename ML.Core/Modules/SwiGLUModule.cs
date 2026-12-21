using System.Numerics;
using ML.Core.Attributes;
using ML.Core.Modules.Initialization;

namespace ML.Core.Modules;

/// <summary>
/// Swish Gated Linear Unit
/// </summary>
[GeneratedModule]
public sealed partial class SwiGLUModule(Matrix gate, Matrix up, Matrix down) : IHiddenModule<Shape2D>
{
    [Weights] public Matrix Gate { get; } = gate;
    [Weights] public Matrix Up { get; } = up;
    [Weights] public Matrix Down { get; } = down;

    public int EmbeddingSize => Up.Shape.RowCount;
    public int HiddenSize => Up.Shape.ColumnCount;

    public SwiGLUModule(Arena arena, int embeddingSize, int hiddenSize) : this(
        arena.AllocateMatrix<Weight>(embeddingSize, hiddenSize),
        arena.AllocateMatrix<Weight>(embeddingSize, hiddenSize),
        arena.AllocateMatrix<Weight>(hiddenSize, embeddingSize)
    )
    { }


    // a = gate * input // gate_projection
    // b = up * input // up_projection
    // h = SiLU(a) ⊙ b // hidden_activation
    // out = h * down // down_projection

    // d_down += h^T * d_out
    // d_h = d_out * down^T
    // d_b = SiLU(a) ⊙ d_h
    // d_SiLU(a) = d_h ⊙ b
    // SiLU'(a) = sig(a) * (1 + a * (1 - sig(a)))
    // d_a = d_SiLU(a) * SiLU'(a)
    // d_up += input^T * d_b
    // d_gate += input^T * d_a
    // d_input = d_a * gate^T + d_b * up^T

    public ReadOnlyMatrix Forward(ReadOnlyMatrix input, Snapshot context)
    {
        var gateProjection = context.Arena.AllocateMatrix<Weight>(input.Shape.RowCount, HiddenSize, clear: false);
        var upProjection = context.Arena.AllocateTensorLike(gateProjection, clear: false);
        var hiddenActivation = context.Arena.AllocateTensorLike(gateProjection, clear: false);
        var downProjection = context.Arena.AllocateTensorLike(input, clear: false);

        input.MatrixMultiply(Gate, gateProjection);
        input.MatrixMultiply(Up, upProjection);

        new SiLUMultiplyOperator().Map(gateProjection, upProjection, hiddenActivation);

        hiddenActivation.MatrixMultiply(Down, downProjection);

        context.Input = input;
        context.GateProjection = gateProjection;
        context.UpProjection = upProjection;
        context.HiddenActivation = hiddenActivation;

        return downProjection;
    }

    public ReadOnlyMatrix Backward(ReadOnlyMatrix outputGradient, Snapshot context, Gradients gradients)
    {
        var hiddenActivationGradient = context.Arena.AllocateTensorLike(context.HiddenActivation, clear: false);
        var upProjectionGradient = context.Arena.AllocateTensorLike(context.UpProjection, clear: false);
        var gateProjectionGradient = context.Arena.AllocateTensorLike(context.GateProjection, clear: false);
        var inputGradient = context.Arena.AllocateTensorLike(context.Input, clear: false);

        context.HiddenActivation.TransposeLeftMatrixMultiplyAdd(outputGradient, gradients.Down);
        outputGradient.TransposeRightMatrixMultiply(Down, hiddenActivationGradient);

        new SiLUMultiplyGradientOperator().Map(context.GateProjection, context.UpProjection, hiddenActivationGradient, (gateProjectionGradient, upProjectionGradient));

        context.Input.TransposeLeftMatrixMultiplyAdd(upProjectionGradient, gradients.Up);
        context.Input.TransposeLeftMatrixMultiplyAdd(gateProjectionGradient, gradients.Gate);

        upProjectionGradient.TransposeRightMatrixMultiply(Up, inputGradient);
        gateProjectionGradient.TransposeRightMatrixMultiplyAdd(Gate, inputGradient);

        return inputGradient;
    }

    partial class Snapshot
    {
        public ReadOnlyMatrix Input { get; set; }
        public ReadOnlyMatrix GateProjection { get; set; }
        public ReadOnlyMatrix UpProjection { get; set; }
        public ReadOnlyMatrix HiddenActivation { get; set; }
    }

    private readonly ref struct SiLUMultiplyOperator : IBinaryOperator<float>, IBinaryOperator<double>
    {
        public Vector<float> Invoke(Vector<float> value, Vector<float> factor) => SiLUOperator.Invoke(value) * factor;
        public Vector<double> Invoke(Vector<double> value, Vector<double> factor) => SiLUOperator.Invoke(value) * factor;
    }

    private readonly ref struct SiLUMultiplyGradientOperator : ITernaryOperator2<float>
    {
        public (Vector<float>, Vector<float>) Invoke(Vector<float> value, Vector<float> factor, Vector<float> resultGradient)
        {
            var sigmoid = 1.0f / SiLUOperator.InverseSigmoid(value);
            var factorGradient = value * sigmoid * resultGradient; // SiLU(value) * resultGradient
            var siluGradient = resultGradient * factor;
            var siluDerivative = SiLUDerivativeOperator.Invoke(value, sigmoid);
            var valueGradient = siluGradient * siluDerivative;
            return (valueGradient, factorGradient);
        }
    }

    [GeneratedAdam(typeof(SwiGLUModule))]
    public sealed partial class Adam;

    public sealed class KaimingInitializer : IModuleInitializer<SwiGLUModule>
    {
        public Random Random { get; init; } = Random.Shared;
        private readonly Weight gain = Weight.Sqrt(2);

        public SwiGLUModule Init(SwiGLUModule module)
        {
            module.Gate.KaimingNormal(fanInAxis: 0, gain, Random);
            module.Up.KaimingNormal(fanInAxis: 0, gain, Random);
            module.Down.KaimingNormal(fanInAxis: 0, gain, Random);
            return module;
        }
    }
}