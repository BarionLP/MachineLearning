using System.Numerics;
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
        var output = snapshot.Arena.AllocateTensorOfShape(snapshot.Input, clear: false);
        SpanOperations.MapTo(new LeakyReLUOp<Weight>(Alpha), input.AsSpan(), output.AsSpan());
        return output;
    }

    public ReadOnlyVector Backward(ReadOnlyVector outputGradient, SimpleModuleSnapshot snapshot, EmptyModuleData gradients)
    {
        var inputGradient = snapshot.Arena.AllocateTensorOfShape(snapshot.Input, clear: false);
        SpanOperations.MapTo(new LeakyReLUGradientOp<Weight>(Alpha), snapshot.Input.AsSpan(), outputGradient.AsSpan(), inputGradient.AsSpan());
        return inputGradient;
    }

    public ReadOnlyMatrix Forward(ReadOnlyMatrix input, SimpleModuleSnapshot snapshot) => Forward(input.Flatten(), snapshot).ToMatrix(input.Shape);
    public ReadOnlyMatrix Backward(ReadOnlyMatrix outputGradient, SimpleModuleSnapshot snapshot, EmptyModuleData gradients) => Backward(outputGradient.Flatten(), snapshot, gradients).ToMatrix(outputGradient.Shape);
    

    private readonly ref struct LeakyReLUOp<T>(T alpha) : IUnaryOperator<T>
        where T : unmanaged, INumberBase<T>, IComparisonOperators<T, T, bool>
    {
        public T Invoke(T input) => input > T.Zero ? input : alpha * input;
        public Vector<T> Invoke(Vector<T> input)
            => SimdHelper.ConditionalSelect(SimdHelper.GreaterThan(input, Vector<T>.Zero), input, input * alpha);
    }

    private readonly ref struct LeakyReLUGradientOp<T>(T alpha) : IBinaryOperator<T>
        where T : unmanaged, INumberBase<T>, IComparisonOperators<T, T, bool>
    {
        public T Invoke(T input, T gradient) => input > T.Zero ? gradient : gradient * alpha;
        public Vector<T> Invoke(Vector<T> input, Vector<T> gradient)
            => SimdHelper.ConditionalSelect(SimdHelper.GreaterThan(input, Vector<T>.Zero), gradient, gradient * alpha);
    }

    IModuleSnapshot IModule.CreateSnapshot(Arena arena) => CreateSnapshot(arena);
    IModuleGradients IModule.CreateGradients(Arena arena) => CreateGradients(arena);
}
