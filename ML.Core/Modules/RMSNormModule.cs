using System.Numerics;
using System.Numerics.Tensors;
using ML.Core.Attributes;
using ML.Core.Modules.Initialization;

namespace ML.Core.Modules;

[GeneratedModule]
public sealed partial class RMSNormModule(Vector gain) : IHiddenModule<Shape2D>
{
    [Weights] public Vector Gain { get; } = gain;

    public RMSNormModule(Arena arena, int columnCount) : this(arena.AllocateVector<Weight>(columnCount))
    {
    }

    // foreach row x in input
    // rms = sqrt(sum(x²)/len(x) + epsilon)
    // x_hat = x / rms
    // out_x = gain * x_hat

    // d_gain += d_out_x * x_hat
    // d_x_hat = d_out * gain
    // weighted_sum = d_x_hat dot x
    // d_x = d_x_hat/rms - x/(len(x)*r³) * weighted_sum

    public ReadOnlyMatrix Forward(ReadOnlyMatrix input, Snapshot context)
    {
        var invRms = context.Arena.AllocateVector<Weight>(input.Shape.RowCount, clear: false);
        var output = context.Arena.AllocateTensorLike(input, clear: false);
        foreach (var i in ..input.Shape.RowCount)
        {
            ForwardRow(input[i], ref invRms[i], output[i]);
        }
        context.Input = input;
        context.InvRMS = invRms;
        context.Output = output;
        return output;
    }

    public ReadOnlyMatrix Backward(ReadOnlyMatrix outputGradient, Snapshot context, Gradients gradients)
    {
        var inputGradient = context.Arena.AllocateTensorLike(context.Input, clear: false);
        foreach (var i in ..outputGradient.Shape.RowCount)
        {
            var invRms = context.InvRMS[i];
            var weightedSum = outputGradient[i].Dot(context.Output[i]);
            var scale = weightedSum * invRms * invRms / context.Input.Shape.ColumnCount;
            new RMSNormRowGradientOp(invRms, scale).Map(context.Input[i], outputGradient[i], Gain, gradients.Gain, (gradients.Gain, inputGradient[i]));
        }

        return inputGradient;
    }

    public void ForwardRow(ReadOnlyVector input, ref Weight invRms, Vector output)
    {
        var sumOfSquares = TensorPrimitives.SumOfSquares(input.AsSpan());
        invRms = 1 / Weight.Sqrt(sumOfSquares / input.Shape.Length + EPSILON);
        new RMSNormRowOp(invRms).Map(input, Gain, output);
    }

    public const Weight EPSILON = 1e-6f;

    private readonly ref struct RMSNormRowOp(Weight invRms) : IBinaryOperator<Weight>
    {
        public Vector<Weight> Invoke(Vector<Weight> x, Vector<Weight> gain) => gain * x * invRms;
    }

    private readonly ref struct RMSNormRowGradientOp(Weight invRms, Weight scale) : IQuaternaryOperator2<Weight>
    {
        public (Vector<Weight>, Vector<Weight>) Invoke(Vector<Weight> input, Vector<Weight> outputGradient, Vector<Weight> gain, Vector<Weight> gainGradient)
        {
            var dGain = gainGradient + outputGradient * input * invRms;
            var dInput = outputGradient * gain * invRms - input * scale;
            return (dGain, dInput);
        }
    }

    partial class Snapshot
    {
        public ReadOnlyVector InvRMS { get; set; }
        public ReadOnlyMatrix Input { get; set; }
        public ReadOnlyMatrix Output { get; set; }
    }


    [GeneratedAdam(typeof(RMSNormModule))]
    public sealed partial class Adam;

    public sealed class Initializer(Weight value = 1) : IModuleInitializer<RMSNormModule>
    {
        public static Initializer Instance { get; } = new();
        public Weight Value { get; } = value;

        public RMSNormModule Init(RMSNormModule module)
        {
            module.Gain.AsSpan().Fill(Value);
            return module;
        }
    }
}