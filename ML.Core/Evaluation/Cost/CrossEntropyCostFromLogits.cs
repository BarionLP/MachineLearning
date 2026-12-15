using System.Buffers;

namespace ML.Core.Evaluation.Cost;

/// <summary>
/// Cross-Entropy Cost Function using SoftMax<br/>
/// requires a linear output<br/>
/// requires expected.Sum() == 1<para/>
/// parts of softmax and cross entropy cancel out in the backwards pass reducing operations, also stabilizes gradients because less divisions
/// </summary>
public sealed class CrossEntropyCostFromLogits : ICostFunction<Shape1D>, ICostFunction<Shape2D>, ICostFunction<Shape1D, int>, ICostFunction<Shape2D, int[]>
{
    public static readonly CrossEntropyCostFromLogits Instance = new();

    public Weight TotalCost(Arena arena, ReadOnlyVector logits, ReadOnlyVector expected)
    {
        NumericsDebug.RequireSameShape(logits.Shape, expected.Shape);

        var probabilities = arena.AllocateTensorOfShape(logits);

        logits.SoftMax(probabilities);

        return ((ICostFunction<Shape1D>)CrossEntropyCostFromProbabilities.Instance).TotalCost(arena, probabilities, expected);
    }

    public void DerivativeTo(ReadOnlyVector logits, ReadOnlyVector expected, Vector destination)
    {
        NumericsDebug.RequireSameShape(logits.Shape, expected.Shape, destination.Shape);

        logits.SoftMax(destination);
        destination.Subtract(expected, destination);
    }

    public Weight TotalCost(Arena arena, ReadOnlyMatrix output, ReadOnlyMatrix expected)
    {
        NumericsDebug.RequireSameShape(output.Shape, expected.Shape);

        Weight sum = 0;
        foreach (var rowIndex in ..output.Shape.RowCount)
        {
            sum += TotalCost(arena, output[rowIndex], expected[rowIndex]);
        }
        return sum;
    }

    public void DerivativeTo(ReadOnlyMatrix output, ReadOnlyMatrix expected, Matrix destination)
    {
        NumericsDebug.RequireSameShape(output.Shape, expected.Shape, destination.Shape);

        foreach (var rowIndex in ..output.Shape.RowCount)
        {
            DerivativeTo(output[rowIndex], expected[rowIndex], destination[rowIndex]);
        }
    }

    public float TotalCost(Arena arena, ReadOnlyVector output, int expected)
    {
        var probabilities = arena.AllocateTensorOfShape(output);
        output.SoftMax(probabilities);
        return -Weight.Log(Weight.Max(probabilities[expected], CrossEntropyCostFromProbabilities.EPSILON));
    }

    public void DerivativeTo(ReadOnlyVector output, int expected, Vector destination)
    {
        output.SoftMax(destination);
        destination[expected] -= 1;
    }

    public float TotalCost(Arena arena, ReadOnlyMatrix output, int[] expected)
    {
        ArgumentOutOfRangeException.ThrowIfNotEqual(output.Shape.RowCount, expected.Length);

        Weight sum = 0;
        foreach (var rowIndex in ..output.Shape.RowCount)
        {
            sum += TotalCost(arena, output[rowIndex], expected[rowIndex]);
        }
        return sum;
    }

    public void DerivativeTo(ReadOnlyMatrix output, int[] expected, Matrix destination)
    {
        ArgumentOutOfRangeException.ThrowIfNotEqual(output.Shape.RowCount, expected.Length);

        foreach (var rowIndex in ..output.Shape.RowCount)
        {
            DerivativeTo(output[rowIndex], expected[rowIndex], destination[rowIndex]);
        }
    }
}