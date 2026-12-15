namespace ML.Core.Modules;

public interface IModule
{
    public ulong ParameterCount { get; }

    public IModuleSnapshot CreateSnapshot(Arena arena);
    public IModuleGradients CreateGradients(Arena arena);
}

public interface IModule<TShape> : IModule
    where TShape : struct, IShape<TShape>
{
    public ReadOnlyTensor<Weight, TShape> Backward(ReadOnlyTensor<Weight, TShape> outputGradient, IModuleSnapshot snapshot, IModuleGradients gradients);
}

public interface IModule<TShape, TSnapshot, TGradients> : IModule<TShape>
    where TShape : struct, IShape<TShape>
    where TSnapshot : IModuleSnapshot
    where TGradients : IModuleGradients
{
    public ReadOnlyTensor<Weight, TShape> Backward(ReadOnlyTensor<Weight, TShape> outputGradient, TSnapshot snapshot, TGradients gradients);
    ReadOnlyTensor<Weight, TShape> IModule<TShape>.Backward(ReadOnlyTensor<Weight, TShape> outputGradient, IModuleSnapshot snapshot, IModuleGradients gradients)
        => Backward(outputGradient, ThrowIf.Not<TSnapshot>(snapshot), ThrowIf.Not<TGradients>(gradients));

    public new TSnapshot CreateSnapshot(Arena arena);
    public new TGradients CreateGradients(Arena arena);

    IModuleSnapshot IModule.CreateSnapshot(Arena arena) => CreateSnapshot(arena);
    IModuleGradients IModule.CreateGradients(Arena arena) => CreateGradients(arena);
}

public interface IModuleSnapshot : IDisposable
{
    public Arena Arena { get; }
}

public interface IModuleGradients
{
    public void Add(IModuleGradients other);
    public void Clear();
}

public interface IModuleGradients<TSelf> : IModuleGradients where TSelf : IModuleGradients
{
    public void Add(TSelf other);
    void IModuleGradients.Add(IModuleGradients other) => Add(ThrowIf.Not<TSelf>(other));
}

public sealed class EmptyModuleData(Arena arena) : IModuleGradients<EmptyModuleData>, IModuleSnapshot
{
    public Arena Arena { get; } = arena;

    public void Add(EmptyModuleData other) { }
    public void Clear() { }
    public void Dispose() { }
}

#pragma warning disable CS9113 // Parameter is unread.
public sealed class SimpleModuleSnapshot(Arena arena, IModule _) : IModuleSnapshot
#pragma warning restore CS9113 // Parameter is unread.
{
    public Arena Arena { get; } = arena;

    public ReadOnlyVector Input { get; set; }

    public void Dispose() { }
}