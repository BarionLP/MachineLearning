using ML.Core.Attributes;

namespace ML.Core.Modules;

[GeneratedModule(IncludeSerializer: true)]
public sealed partial class LinearMatrixModule(Matrix weights, Vector biases) : IHiddenModule<Shape2D>
{
    [Weights] public Matrix Weights { get; } = weights;
    [Weights] public Vector Biases { get; } = biases;

    public int InputColumnCount => Weights.Shape.RowCount;
    public int OutputColumnCount => Weights.Shape.ColumnCount;

    public LinearMatrixModule(Arena arena, int inputColumnCount, int outputColumnCount)
        : this(arena.AllocateMatrix<Weight>(inputColumnCount, outputColumnCount), arena.AllocateVector<Weight>(outputColumnCount)) { }

    public ReadOnlyMatrix Forward(ReadOnlyMatrix input, Snapshot context)
    {
        Debug.Assert(input.Shape.ColumnCount == InputColumnCount);

        context.Input = input;

        var weighted = context.Arena.AllocateMatrix<Weight>(input.Shape.RowCount, OutputColumnCount);
        input.MatrixMultiply(Weights, weighted);

        var biased = context.Arena.AllocateMatrix<Weight>(input.Shape.RowCount, OutputColumnCount);
        foreach (var rowIndex in ..weighted.Shape.RowCount)
        {
            weighted[rowIndex].Add(Biases, biased[rowIndex]);
        }
        return biased;
    }

    public ReadOnlyMatrix Backward(ReadOnlyMatrix outputGradient, Snapshot context, Gradients gradients)
    {
        foreach (var rowIndex in ..outputGradient.Shape.RowCount)
        {
            gradients.Biases.Add(outputGradient[rowIndex], gradients.Biases);
        }

        var inputGradient = context.Arena.AllocateTensorOfShape(context.Input);
        context.Input.TransposeLeftMatrixMultiplyAdd(outputGradient, gradients.Weights);
        outputGradient.TransposeRightMatrixMultiply(Weights, inputGradient);
        return inputGradient;
    }

    partial class Snapshot
    {
        public ReadOnlyMatrix Input { get; set; }
    }

    [GeneratedAdam(typeof(LinearMatrixModule))]
    public sealed partial class Adam;
}