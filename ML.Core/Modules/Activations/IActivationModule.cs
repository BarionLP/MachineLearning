namespace ML.Core.Modules.Activations;

public interface IActivationModule : IModule;
public interface IActivationModule<TShape> : IActivationModule, IHiddenModule<TShape>
    where TShape : struct, IShape<TShape>;
public interface IActivationModule<TShape, TSnapshot> : IActivationModule<TShape>, IHiddenModule<TShape, TSnapshot, EmptyModuleData> 
    where TShape : struct, IShape<TShape>
    where TSnapshot : IModuleSnapshot;
