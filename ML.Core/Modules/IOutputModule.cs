namespace ML.Core.Modules;

public interface IOutputModule<TShape, TOut> : IModule<TShape>
    where TShape : struct, IShape<TShape>
{
    public (TOut Output, Weight Confidence, ReadOnlyTensor<Weight, TShape> Weights) Forward(ReadOnlyTensor<Weight, TShape> input, IModuleSnapshot snapshot);
}

public interface IOutputModule<TShape, TOut, TSnapshot, TGradients> : IOutputModule<TShape, TOut>, IModule<TShape, TSnapshot, TGradients>
    where TShape : struct, IShape<TShape>
    where TSnapshot : IModuleSnapshot
    where TGradients : IModuleGradients
{

    public (TOut Output, Weight Confidence, ReadOnlyTensor<Weight, TShape> Weights) Forward(ReadOnlyTensor<Weight, TShape> input, TSnapshot snapshot);
    (TOut Output, Weight Confidence, ReadOnlyTensor<Weight, TShape> Weights) IOutputModule<TShape, TOut>.Forward(ReadOnlyTensor<Weight, TShape> input, IModuleSnapshot snapshot)
        => Forward(input, ThrowIf.Not<TSnapshot>(snapshot));
}
