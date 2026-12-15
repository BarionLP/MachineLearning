using ML.Core.Modules.Initialization;

namespace ML.Core.Modules;

public sealed class SequenceModule<TShape> : IHiddenModule<TShape, SequenceModule<TShape>.Snapshot, SequenceModule<TShape>.Gradients>
    where TShape : struct, IShape<TShape>
{
    public required ImmutableArray<IHiddenModule<TShape>> Inner { get; init; }

    public ReadOnlyTensor<Weight, TShape> Forward(ReadOnlyTensor<Weight, TShape> input, Snapshot snapshot)
    {
        Debug.Assert(Inner.Length == snapshot.Inner.Length);
        return Inner.Zip(snapshot.Inner).Aggregate(input, static (input, m) => m.First.Forward(input, m.Second));
    }

    public ReadOnlyTensor<Weight, TShape> Backward(ReadOnlyTensor<Weight, TShape> outputGradient, Snapshot snapshot, Gradients gradients)
    {
        Debug.Assert(Inner.Length == snapshot.Inner.Length);
        Debug.Assert(Inner.Length == gradients.Inner.Length);

        foreach (var i in Inner.IndexRange.Reversed())
        {
            outputGradient = Inner[i].Backward(outputGradient, snapshot.Inner[i], gradients.Inner[i]);
        }

        return outputGradient;
    }

    public ulong ParameterCount => Inner.Sum(static m => m.ParameterCount);
    public Snapshot CreateSnapshot(Arena arena) => new(arena, this);
    public Gradients CreateGradients(Arena arena) => new(arena, this);

    public sealed class Snapshot(Arena arena, SequenceModule<TShape> module) : IModuleSnapshot
    {
        public Arena Arena { get; } = arena;
        public ImmutableArray<IModuleSnapshot> Inner { get; } = [.. module.Inner.Select(m => m.CreateSnapshot(arena))];

        public void Dispose()
        {
            Inner.ForEach(static i => i.Dispose());
        }
    }

    public sealed class Gradients(Arena arena, SequenceModule<TShape> module) : IModuleGradients<Gradients>
    {
        public ImmutableArray<IModuleGradients> Inner { get; } = [.. module.Inner.Select(m => m.CreateGradients(arena))];

        public void Add(Gradients other)
        {
            Debug.Assert(Inner.Length == other.Inner.Length);
            foreach (var (left, right) in Inner.Zip(other.Inner))
            {
                left.Add(right);
            }
        }

        public void Clear()
        {
            Inner.ForEach(static m => m.Clear());
        }
    }

    static SequenceModule()
    {
        Training.AdamOptimizer.Registry.Register<SequenceModule<TShape>>(static (arena, o, module) => new Adam(arena, o, module));
    }

    public sealed class Adam(Arena arena, Training.AdamOptimizer optimizer, SequenceModule<TShape> module) : Training.IModuleOptimizer<Gradients>
    {
        public ImmutableArray<Training.IModuleOptimizer> SubOptimizers { get; } = [.. module.Inner.Select(module => optimizer.CreateModuleOptimizer(arena, module))];
        public Training.AdamOptimizer Optimizer { get; } = optimizer;

        public void Apply(Gradients gradients)
        {
            Debug.Assert(gradients.Inner.Length == SubOptimizers.Length);
            SubOptimizers.Zip(gradients.Inner).ForEach(static p => p.First.Apply(p.Second));
        }

        public void FullReset()
        {
            SubOptimizers.ForEach(static sub => sub.FullReset());
        }
    }

    public sealed class SharedInitializer : IModuleInitializer<SequenceModule<TShape>>
    {
        public IModuleInitializer Inner { get; init; } = EmptyModuleInitializer.Instance;

        public SequenceModule<TShape> Init(SequenceModule<TShape> module)
        {
            module.Inner.ForEach(m => Inner.Init(m));
            return module;
        }
    }

    public sealed class Initializer : IModuleInitializer<SequenceModule<TShape>>
    {
        public required ImmutableArray<IModuleInitializer> Inner { get; init; }

        public SequenceModule<TShape> Init(SequenceModule<TShape> module)
        {
            module.Inner.Zip(Inner).ForEach(static p => p.Second.Init(p.First));
            return module;
        }
    }
}

// public sealed class SequenceModuleConverter<TArch> : ISerializationConverter<SequenceModule<TArch>>
// {
//     public static Result<SequenceModule<TArch>, DeserializationError> TryReadValue(IAmetrinReader reader)
//     {
//         var modules = reader.TryReadArrayValue(AmetrinSerializer.TryDeserialize<IHiddenModule<TArch>>);
//         return modules.Map(static modules => new SequenceModule<TArch> { Inner = ImmutableCollectionsMarshal.AsImmutableArray(modules) });
//     }

//     public static void WriteValue(IAmetrinWriter writer, SequenceModule<TArch> value)
//     {
//         writer.WriteArrayValue(value.Inner.AsSpan(), AmetrinSerializer.WriteDynamic);
//     }
// }