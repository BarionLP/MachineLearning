using ML.Core.Attributes;

namespace ML.Core.Modules.Activations;

[GeneratedModule(IncludeSerializer: true)]
public sealed partial class LeakyReLUActivation(Weight alpha = 0.01f) : IActivationModule<Shape1D, SimpleModuleSnapshot>, IActivationModule<Shape2D, SimpleModuleSnapshot>
{
    public static LeakyReLUActivation Instance => field ??= new();

    public Weight Alpha { get; } = alpha;

    public ReadOnlyVector Forward(ReadOnlyVector input, SimpleModuleSnapshot snapshot)
    {
        snapshot.Input = input;
        var output = snapshot.Arena.AllocateTensorOfShape(snapshot.Input);
        SpanOperations.MapTo<LeakyReLUOp, Weight>(Alpha, input.AsSpan(), output.AsSpan());
        return output;
    }

    public ReadOnlyVector Backward(ReadOnlyVector outputGradient, SimpleModuleSnapshot snapshot, EmptyModuleData gradients)
    {
        var inputGradient = snapshot.Arena.AllocateTensorOfShape(snapshot.Input);
        SpanOperations.MapTo<LeakyReLUGradientOp, Weight>(Alpha, snapshot.Input.AsSpan(), outputGradient.AsSpan(), inputGradient.AsSpan());
        return inputGradient;
    }

    public ReadOnlyMatrix Forward(ReadOnlyMatrix input, SimpleModuleSnapshot snapshot) => Forward(input.Flatten(), snapshot).ToMatrix(input.Shape);
    public ReadOnlyMatrix Backward(ReadOnlyMatrix outputGradient, SimpleModuleSnapshot snapshot, EmptyModuleData gradients) => Backward(outputGradient.Flatten(), snapshot, gradients).ToMatrix(outputGradient.Shape);
    

    private readonly ref struct LeakyReLUOp : IUnaryOperator<Weight>
    {
        public static Weight Invoke(in Weight alpha, Weight input) => input > 0 ? input : alpha * input;
        public static SimdVector Invoke(in Weight alpha, SimdVector input)
            => SimdVectorHelper.ConditionalSelect(SimdVectorHelper.GreaterThan(input, SimdVector.Zero), input, input * alpha);
    }

    private readonly ref struct LeakyReLUGradientOp : IBinaryOperator<Weight>
    {
        public static Weight Invoke(in Weight alpha, Weight input, Weight gradient) => input > 0 ? gradient : gradient * alpha;
        public static SimdVector Invoke(in Weight alpha, SimdVector input, SimdVector gradient)
            => SimdVectorHelper.ConditionalSelect(SimdVectorHelper.GreaterThan(input, SimdVector.Zero), gradient, gradient * alpha);
    }

    IModuleSnapshot IModule.CreateSnapshot(Arena arena) => CreateSnapshot(arena);
    IModuleGradients IModule.CreateGradients(Arena arena) => CreateGradients(arena);
}
