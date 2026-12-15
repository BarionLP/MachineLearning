namespace ML.Core.Modules;

public interface IHiddenModule<TShape> : IInputModule<ReadOnlyTensor<Weight, TShape>, TShape> where TShape : struct, IShape<TShape>;

public interface IHiddenModule<TShape, TSnapshot, TGradients> : IHiddenModule<TShape>, IModule<TShape, TSnapshot, TGradients>
    where TSnapshot : IModuleSnapshot
    where TGradients : IModuleGradients
    where TShape : struct, IShape<TShape>
{
    public ReadOnlyTensor<Weight, TShape> Forward(ReadOnlyTensor<Weight, TShape> input, TSnapshot snapshot);
    ReadOnlyTensor<Weight, TShape> IInputModule<ReadOnlyTensor<Weight, TShape>, TShape>.Forward(ReadOnlyTensor<Weight, TShape> input, IModuleSnapshot snapshot)
        => Forward(input, ThrowIf.Not<TSnapshot>(snapshot));
}