namespace ML.Core.Evaluation.Cost;

public interface ICostFunction<TShape, TTarget>
    where TShape : struct, IShape<TShape>
    where TTarget : allows ref struct
{
    public Weight TotalCost(Arena arena, ReadOnlyTensor<Weight, TShape> output, TTarget expected);
    public void DerivativeTo(ReadOnlyTensor<Weight, TShape> output, TTarget expected, Tensor<Weight, TShape> destination);
}

public interface ICostFunction<TShape> : ICostFunction<TShape, ReadOnlyTensor<Weight, TShape>>
    where TShape : struct, IShape<TShape>;

public interface ICostFunction : ICostFunction<Shape1D>
{
    internal Weight Cost(Weight output, Weight expected);
    Weight ICostFunction<Shape1D, ReadOnlyVector>.TotalCost(Arena arena, ReadOnlyVector output, ReadOnlyVector expected)
    {
        NumericsDebug.RequireSameShape(output.Shape, expected.Shape);
        var totalCost = 0.0f;

        foreach (var i in ..output.Shape.Length)
        {
            totalCost += Cost(output[i], expected[i]);
        }

        return totalCost;
    }

    internal Weight Derivative(Weight output, Weight expected);

    void ICostFunction<Shape1D, ReadOnlyVector>.DerivativeTo(ReadOnlyVector output, ReadOnlyVector expected, Vector destination)
    {
        NumericsDebug.RequireSameShape(output.Shape, expected.Shape, destination.Shape);
        for (int i = 0; i < destination.Shape.Length; i++)
        {
            destination[i] = Derivative(output[i], expected[i]);
        }
    }
}