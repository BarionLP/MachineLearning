using ML.Core.Attributes;

namespace ML.Core.Modules;

[GeneratedModule(IncludeSerializer: true)]
public sealed partial class IndexUnembeddingModule(Matrix unembeddingMatrix, bool weightedRandom) : IOutputModule<Shape2D, int>
{
    //[SubModule] public IndexOutputModule Output { get; } = output;
    [Weights] public Matrix UnembeddingMatrix { get; } = unembeddingMatrix; // stored transposed to enable weight sharing with embedding module

    [Property] public bool WeightedRandom { get; } = weightedRandom;

    public int TokenCount => UnembeddingMatrix.Shape.RowCount;
    public int EmbeddingSize => UnembeddingMatrix.Shape.ColumnCount;

    public bool OutputLogits { get; set; } = false;
    public Random Random { get; set; } = Random.Shared;

    public IndexUnembeddingModule(Arena arena, int tokenCount, int embeddingSize, bool weightedRandom)
        : this(arena.AllocateMatrix<Weight>(tokenCount, embeddingSize), weightedRandom) { }

    public (int Output, Weight Confidence, ReadOnlyMatrix Weights) Forward(ReadOnlyMatrix input, Snapshot context)
    {
        Debug.Assert(input.Shape.ColumnCount == EmbeddingSize);

        context.Input = input;

        var unembedded = context.Arena.AllocateMatrix<Weight>(input.Shape.RowCount, TokenCount);
        foreach (var i in ..input.Shape.RowCount)
        {
            UnembeddingMatrix.VectorMultiply(input[i], unembedded[i]);
        }

        if (!OutputLogits)
        {
            foreach (var rowIndex in ..unembedded.Shape.RowCount)
            {
                unembedded[rowIndex].SoftMax(unembedded[rowIndex]);
            }
        }

        var index = WeightedRandom && !OutputLogits ? IndexOutputModule.GetWeightedRandomIndex(unembedded[^1], Random) : unembedded[^1].IndexOfMax();
        return (index, unembedded[^1][index], unembedded);
    }

    public ReadOnlyMatrix Backward(ReadOnlyMatrix outputGradient, Snapshot context, Gradients gradients)
    {
        Debug.Assert(outputGradient.Shape.ColumnCount == TokenCount);
        Debug.Assert(OutputLogits);

        var inputGradient = context.Arena.AllocateTensorOfShape(context.Input);
        foreach (var i in ..context.Input.Shape.RowCount)
        {
            VectorExtensions.MultiplyToMatrixAdd(outputGradient[i], context.Input[i], gradients.UnembeddingMatrix);
            UnembeddingMatrix.VectorMultiplyTransposed(outputGradient[i], inputGradient[i]);
        }

        return inputGradient;
    }

    partial class Snapshot
    {
        public ReadOnlyMatrix Input { get; set; }
    }

    [GeneratedAdam(typeof(IndexUnembeddingModule))]
    public sealed partial class Adam;
}
