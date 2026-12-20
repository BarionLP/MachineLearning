using System.Diagnostics.CodeAnalysis;
using ML.Core.Attributes;
using ML.Core.Modules.Activations;
using ML.Core.Modules.Initialization;

namespace ML.Core.Modules;

[GeneratedModule(IncludeSerializer: true)]
public sealed partial class LinearVectorModule : IHiddenModule<Shape1D>
{
    [Weights] public Matrix Weights { get; }
    [Weights] public Vector Biases { get; }

    public int InputNodes => Weights.Shape.ColumnCount;
    public int OutputNodes => Weights.Shape.RowCount;

    public LinearVectorModule(Arena arena, int inputNodes, int outputNodes)
    {
        Weights = arena.AllocateMatrix<Weight>(outputNodes, inputNodes);
        Biases = arena.AllocateVector<Weight>(outputNodes);
    }

    [SetsRequiredMembers]
    public LinearVectorModule(Matrix weights, Vector biases)
    {
        Debug.Assert(weights.Shape.RowCount == biases.Shape.Length);
        Weights = weights;
        Biases = biases;
    }

    public ReadOnlyVector Forward(ReadOnlyVector input, Snapshot context)
    {
        Debug.Assert(input.Shape.Length == InputNodes);
        context.Input = input;
        var weighted = context.Arena.AllocateVector<Weight>(OutputNodes);
        Weights.VectorMultiply(input, weighted);
        weighted.Add(Biases, weighted);
        return weighted;
    }

    public ReadOnlyVector Backward(ReadOnlyVector outputGradient, Snapshot context, Gradients gradients)
    {
        gradients.Biases.Add(outputGradient, gradients.Biases);

        var inputGradient = context.Arena.AllocateTensorLike(context.Input);
        VectorExtensions.MultiplyToMatrixAdd(outputGradient, context.Input, gradients.Weights);
        Weights.VectorMultiplyTransposed(outputGradient, inputGradient);
        NumericsDebug.AssertValidNumbers(inputGradient);
        return inputGradient;
    }

    partial class Snapshot
    {
        public ReadOnlyVector Input { get; set; }
    }

    [GeneratedAdam(typeof(LinearVectorModule))]
    public sealed partial class Adam;
}

public static class LinearModule
{
    /// <summary>
    /// suited for (Leaky)ReLU<br/>
    /// not suited for SoftMax/Sigmoid
    /// </summary>
    public sealed class KaimingInitializer(IActivationModule activation) : IModuleInitializer<LinearVectorModule>, IModuleInitializer<LinearMatrixModule>
    {
        public Random Random { get; init; } = Random.Shared;
        private readonly Weight gain = InitializationHelper.GetKaimingGain(activation);
        public LinearVectorModule Init(LinearVectorModule module)
        {
            Init(module.Weights, module.Biases, fanInAxis: 1); // output x input
            return module;
        }

        public LinearMatrixModule Init(LinearMatrixModule module)
        {
            Init(module.Weights, module.Biases, fanInAxis: 0); // input x output
            return module;
        }

        public void Init(Matrix weights, Vector biases, int fanInAxis)
        {
            // Debug.Assert(module.Activation is not SoftMaxActivation);
            weights.KaimingNormal(fanInAxis, gain, Random);
            biases.Normal(0, 0.1f, Random);
        }

        IModule IModuleInitializer.Init(IModule module)
            => module is LinearVectorModule vector ? Init(vector) : module is LinearMatrixModule matrix ? Init(matrix) : throw new UnreachableException();
    }

    /// <summary>
    /// suited for SoftMax/Sigmoid<br/>
    /// not suited for (Leaky)ReLU
    /// </summary>
    public sealed class XavierInitializer : IModuleInitializer<LinearVectorModule>, IModuleInitializer<LinearMatrixModule>
    {
        public static XavierInitializer Instance => field ??= new();
        public Random Random { get; init; } = Random.Shared;
        public LinearVectorModule Init(LinearVectorModule module)
        {
            Init(module.Weights, module.Biases);
            return module;
        }

        public LinearMatrixModule Init(LinearMatrixModule module)
        {
            Init(module.Weights, module.Biases);
            return module;
        }

        public void Init(Matrix weights, Vector biases)
        {
            weights.XavierUniform(Random);
            biases.Normal(0, 0.1f, Random);
        }

        IModule IModuleInitializer.Init(IModule module)
            => module is LinearVectorModule vector ? Init(vector) : module is LinearMatrixModule matrix ? Init(matrix) : throw new UnreachableException();
    }
}