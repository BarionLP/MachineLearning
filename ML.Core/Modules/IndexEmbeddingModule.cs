using ML.Core.Attributes;
using ML.Core.Training;

namespace ML.Core.Modules;

[GeneratedModule(IncludeSerializer: true)]
public sealed partial class IndexEmbeddingModule(Matrix embeddingMatrix) : IInputModule<int[], Shape<Ametrin.Numerics.Shape1D>>
{
    [Weights] public Matrix EmbeddingMatrix { get; } = embeddingMatrix;

    public int TokenCount => EmbeddingMatrix.Shape.RowCount;
    public int EmbeddingSize => EmbeddingMatrix.Shape.ColumnCount;

    public IndexEmbeddingModule(Arena arena, int tokenCount, int embeddingSize)
        : this(arena.AllocateMatrix<Weight>(tokenCount, embeddingSize)) { }

    public ReadOnlyMatrix Forward(int[] input, Snapshot snapshot)
    {
        snapshot.Input = input;
        var output = snapshot.Arena.AllocateMatrix<Weight>(input.Length, EmbeddingSize);
        foreach (var i in ..input.Length)
        {
            GetEmbedding(input[i]).CopyTo(output[i].AsSpan());
        }

        return output;
    }

    public ReadOnlyMatrix Backward(ReadOnlyMatrix outputGradients, Snapshot snapshot, Gradients gradients)
    {
        foreach (var i in ..snapshot.Input.Length)
        {
            var token = snapshot.Input[i];
            gradients.TouchedTokens.Add(token);
            var embeddingGradient = gradients.EmbeddingMatrix[token];
            embeddingGradient.Add(outputGradients[i], embeddingGradient);
        }

        return default;
    }

    private Span<Weight> GetEmbedding(int index)
    {
        if (index < 0 || index >= EmbeddingMatrix.Shape.RowCount)
        {
            throw new ArgumentException($"Unknown token: {index}");
        }

        return EmbeddingMatrix[index].AsSpan();
    }

    static IndexEmbeddingModule()
    {
        AdamOptimizer.Registry.Register<IndexEmbeddingModule>(static (arena, op, module) => new Adam(arena, op, module));
    }


    partial class Snapshot
    {
        public int[] Input { get; set; } = [];
    }

    partial class Gradients
    {
        public HashSet<int> TouchedTokens { get; } = [];

        private void OnAdd(Gradients other)
        {
            TouchedTokens.UnionWith(other.TouchedTokens);
        }

        private void OnClear()
        {
            TouchedTokens.Clear();
        }
    }

    public partial class Adam(Arena arena, AdamOptimizer optimizer, IndexEmbeddingModule module) : IModuleOptimizer<Gradients>
    {
        public IndexEmbeddingModule Module { get; } = module;
        public AdamOptimizer Optimizer { get; } = optimizer;

        public Matrix FirstMomentEmbeddingMatrix { get; } = arena.AllocateTensorOfShape(module.EmbeddingMatrix.AsReadOnly());
        public Matrix SecondMomentEmbeddingMatrix { get; } = arena.AllocateTensorOfShape(module.EmbeddingMatrix.AsReadOnly());

        public void Apply(Gradients gradients)
        {
            foreach (var token in gradients.TouchedTokens)
            {
                var gradient = gradients.EmbeddingMatrix[token].AsSpan();
                var firstMoment = FirstMomentEmbeddingMatrix[token].AsSpan();
                var secondMoment = SecondMomentEmbeddingMatrix[token].AsSpan();
                var weights = Module.EmbeddingMatrix[token].AsSpan();

                SpanOperations.MapTo(Optimizer.FirstMomentEstimateOperation, firstMoment, gradient, firstMoment);
                SpanOperations.MapTo(Optimizer.SecondMomentEstimateOperation, secondMoment, gradient, secondMoment);
                SpanOperations.MapTo(Optimizer.WeightReductionOperation, weights, firstMoment, secondMoment, weights);
            }

            NumericsDebug.AssertValidNumbers(FirstMomentEmbeddingMatrix);
            NumericsDebug.AssertValidNumbers(SecondMomentEmbeddingMatrix);
        }

        public void FullReset()
        {
            FirstMomentEmbeddingMatrix.AsSpan().Clear();
            SecondMomentEmbeddingMatrix.AsSpan().Clear();
        }
    }
}
