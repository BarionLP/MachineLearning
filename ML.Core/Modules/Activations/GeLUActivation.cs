using System.Numerics;
using ML.Core.Attributes;

namespace ML.Core.Modules.Activations;

/// <summary>
/// Gaussian Error Linear Unit
/// </summary>
[GeneratedModule(IncludeSerializer: true)]
public sealed partial class GeLUActivation : IActivationModule<Shape1D, SimpleModuleSnapshot>
{
    public static GeLUActivation Instance => field ??= new();

    public ReadOnlyVector Forward(ReadOnlyVector input, SimpleModuleSnapshot snapshot)
    {
        snapshot.Input = input;
        var output = snapshot.Arena.AllocateTensorOfShape(snapshot.Input);
        SpanOperations.MapTo(new GeLUOp(), input.AsSpan(), output.AsSpan());
        return output;
    }

    public ReadOnlyVector Backward(ReadOnlyVector outputGradient, SimpleModuleSnapshot snapshot, EmptyModuleData gradients)
    {
        var inputGradient = snapshot.Arena.AllocateTensorOfShape(snapshot.Input);
        SpanOperations.MapTo(new GeLUGradientOp(), snapshot.Input.AsSpan(), outputGradient.AsSpan(), inputGradient.AsSpan());
        return inputGradient;
    }

    private const Weight Coeff = (Weight)0.7978845608028654; // Weight.Sqrt(2 / Weight.Pi);
    private const Weight Alpha = (Weight)0.044715;
    private readonly ref struct GeLUOp : IUnaryOperator<Weight>
    {
        public Weight Invoke(Weight input)
        {
            var input3 = input * input * input;
            var inner = Coeff * (input + Alpha * input3);
            return (Weight)0.5 * input * (1 + Weight.Tanh(inner));
        }

        public Vector<Weight> Invoke(Vector<Weight> input)
        {
            var input3 = input * input * input;
            var inner = Coeff * (input + Alpha * input3);
            return (Weight)0.5 * input * (SimdHelper.Create<Weight>(1) + new TanhOperator().Invoke(inner));
        }
    }

    private readonly ref struct GeLUGradientOp : IBinaryOperator<Weight>
    {
        private const Weight Alpha3 = (Weight)0.134145; // 3 * Alpha

        public Weight Invoke(Weight input, Weight gradient)
        {
            var input2 = input * input;
            var input3 = input2 * input;

            var inner = Coeff * (input + Alpha * input3);
            var t = Weight.Tanh(inner);
            var sech2 = 1 - t * t;
            var dGeLU = (Weight)0.5 * (1 + t) + (Weight)0.5 * input * sech2 * Coeff * (1 + Alpha3 * input2);
            return dGeLU * gradient;
        }

        public Vector<Weight> Invoke(Vector<Weight> input, Vector<Weight> gradient)
        {
            var input2 = input * input;
            var input3 = input2 * input;

            var inner = Coeff * (input + Alpha * input3);
            var t = new TanhOperator().Invoke(inner);
            var sech2 = Vector<Weight>.One - t * t;
            var dGeLU = (Weight)0.5 * (Vector<Weight>.One + t) + (Weight)0.5 * input * sech2 * Coeff * (Vector<Weight>.One + Alpha3 * input2);
            return dGeLU * gradient;
        }
    }
}