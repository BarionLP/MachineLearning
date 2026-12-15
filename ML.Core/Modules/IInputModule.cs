namespace ML.Core.Modules;

public interface IInputModule<in TIn, TShape> : IModule<TShape>
    where TShape : struct, IShape<TShape>
{
    public ReadOnlyTensor<Weight, TShape> Forward(TIn input, IModuleSnapshot snapshot);
}

public interface IInputModule<TIn, TShape, TSnapshot, TGradients> : IInputModule<TIn, TShape>, IModule<TShape, TSnapshot, TGradients>
    where TShape : struct, IShape<TShape>
    where TSnapshot : IModuleSnapshot
    where TGradients : IModuleGradients
{
    public ReadOnlyTensor<Weight, TShape> Forward(TIn input, TSnapshot snapshot);
    ReadOnlyTensor<Weight, TShape> IInputModule<TIn, TShape>.Forward(TIn input, IModuleSnapshot snapshot)
        => Forward(input, ThrowIf.Not<TSnapshot>(snapshot));
}
