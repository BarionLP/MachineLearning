using System.Diagnostics.CodeAnalysis;
using Ametrin.Serializer;
using ML.Core.Attributes;
using ML.Core.Modules.Initialization;
using ML.Core.Training;

namespace ML.Core.Modules;

[GeneratedModule(IncludeSerializer: true)]
public sealed partial class EmbeddedModule<TIn, TShape, TOut> : IModule<TShape>, IEmbeddedModule<TIn, TOut>
    where TShape : struct, IShape<TShape>
{
    [SubModule] public required IInputModule<TIn, TShape> Input { get; init; }
    [SubModule] public required IHiddenModule<TShape> Hidden { get; init; }
    [SubModule] public required IOutputModule<TShape, TOut> Output { get; init; }

    public EmbeddedModule() { }

    [SetsRequiredMembers]
    public EmbeddedModule(IInputModule<TIn, TShape> input, IHiddenModule<TShape> hidden, IOutputModule<TShape, TOut> output)
    {
        Input = input;
        Hidden = hidden;
        Output = output;
    }

    public (TOut Output, Weight Confidence, ReadOnlyTensor<Weight, TShape> Weights) Forward(TIn input, Snapshot snapshot)
    {
        return Output.Forward(Hidden.Forward(Input.Forward(input, snapshot.Input), snapshot.Hidden), snapshot.Output);
    }

    public ReadOnlyTensor<Weight, TShape> Backward(ReadOnlyTensor<Weight, TShape> outputGradient, Snapshot snapshot, Gradients gradients)
    {
        return Input.Backward(Hidden.Backward(Output.Backward(outputGradient, snapshot.Output, gradients.Output), snapshot.Hidden, gradients.Hidden), snapshot.Input, gradients.Input);
    }

    (TOut Output, Weight Confidence) IEmbeddedModule<TIn, TOut>.Forward(TIn input, IModuleSnapshot snapshot)
    {
        var (output, confidence, _) = Forward(input, (Snapshot)snapshot);
        return (output, confidence);
    }

    static EmbeddedModule()
    {
        AdamOptimizer.Registry.Register<EmbeddedModule<TIn, TShape, TOut>>(static (arena, o, module) => new Adam(arena, o, module));
    }

    public sealed class Adam(Arena arena, AdamOptimizer optimizer, EmbeddedModule<TIn, TShape, TOut> module) : IModuleOptimizer<Gradients>
    {
        public IModuleOptimizer Input { get; } = optimizer.CreateModuleOptimizer(arena, module.Input);
        public IModuleOptimizer Hidden { get; } = optimizer.CreateModuleOptimizer(arena, module.Hidden);
        public IModuleOptimizer Output { get; } = optimizer.CreateModuleOptimizer(arena, module.Output);

        public void Apply(Gradients gradients)
        {
            Input.Apply(gradients.Input);
            Hidden.Apply(gradients.Hidden);
            Output.Apply(gradients.Output);
        }

        public void FullReset()
        {
            Input.FullReset();
            Hidden.FullReset();
            Output.FullReset();
        }
    }

    public sealed class Initializer : IModuleInitializer<EmbeddedModule<TIn, TShape, TOut>>
    {
        public IModuleInitializer Input { get; init; } = EmptyModuleInitializer.Instance;
        public IModuleInitializer Hidden { get; init; } = EmptyModuleInitializer.Instance;
        public IModuleInitializer Output { get; init; } = EmptyModuleInitializer.Instance;

        public EmbeddedModule<TIn, TShape, TOut> Init(EmbeddedModule<TIn, TShape, TOut> module)
        {
            Input.Init(module.Input);
            Hidden.Init(module.Hidden);
            Output.Init(module.Output);

            return module;
        }
    }
}

public interface IEmbeddedModule<TIn, TOut> : IModule
{
    public (TOut Output, Weight Confidence) Forward(TIn input, IModuleSnapshot snapshot);
}