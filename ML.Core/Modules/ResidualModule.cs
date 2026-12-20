using ML.Core.Attributes;

namespace ML.Core.Modules;

[GeneratedModule]
public sealed partial class ResidualModule<TShape>(IHiddenModule<TShape> inner) : IHiddenModule<TShape>
    where TShape : struct, IShape<TShape>
{
    [SubModule] public IHiddenModule<TShape> Inner { get; } = inner;

    public ReadOnlyTensor<Weight, TShape> Forward(ReadOnlyTensor<Weight, TShape> input, Snapshot context)
    {
        var output = context.Arena.AllocateTensorLike(input, clear: false);

        input.Add(Inner.Forward(input, context.Inner), output);

        return output;
    }

    public ReadOnlyTensor<Weight, TShape> Backward(ReadOnlyTensor<Weight, TShape> outputGradient, Snapshot context, Gradients gradients)
    {
        var inputGradient = context.Arena.AllocateTensorLike(outputGradient, clear: false);

        outputGradient.Add(Inner.Backward(outputGradient, context.Inner, gradients.Inner), inputGradient);

        return inputGradient;
    }

    static ResidualModule()
    {
        Training.AdamOptimizer.Registry.Register<ResidualModule<TShape>>(static (arena, optimizer, module) => new Adam(arena, optimizer, module));
    }

    public sealed class Adam(Arena arena, Training.AdamOptimizer optimizer, ResidualModule<TShape> module) : Training.IModuleOptimizer<Gradients>
    {
        private readonly Training.IModuleOptimizer inner = optimizer.CreateModuleOptimizer(arena, module.Inner);

        public void Apply(Gradients gradients) => inner.Apply(gradients.Inner);
        public void Reset() => inner.Reset();
    }
}