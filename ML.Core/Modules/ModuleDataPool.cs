using System.Collections.Concurrent;

namespace ML.Core.Modules;

public sealed class ModuleDataPool(Func<Arena, IModuleSnapshot> snapshotGetter, Func<Arena, IModuleGradients> gradientGetter)
{
    private readonly ConcurrentStack<IModuleGradients> gradientCache = [];
    private readonly ConcurrentStack<IModuleSnapshot> snaphotCache = [];
    private readonly ConcurrentBag<Arena> gradientArenas = [];

    public int UnusedItems => gradientCache.Count;

    public ModuleDataPool(IModule module)
    : this(module.CreateSnapshot, module.CreateGradients)
    {

    }

    public RentedSnapshotsMarker RentContext()
    {
        var rented = snaphotCache.TryPop(out var snapshots) ? snapshots : snapshotGetter(new Arena());
        return new(this, rented);
    }

    public IModuleGradients RentGradients()
    {
        if (gradientCache.TryPop(out var gradients))
        {
            return gradients;
        }

        var arena = new Arena();
        gradientArenas.Add(arena);
        return gradientGetter(arena);
    }


    public void Return(IModuleGradients gradients)
    {
        Debug.Assert(!gradientCache.Contains(gradients));
        gradients.Clear();
        gradientCache.Push(gradients);
    }

    public void Return(IModuleSnapshot context)
    {
        Debug.Assert(!snaphotCache.Contains(context));
        context.Arena.Reset();
        // snapshots are always overriden, so no reset
        snaphotCache.Push(context);
    }

    public void Clear()
    {
        foreach(var snapshot in snaphotCache)
        {
            snapshot.Dispose();
            snapshot.Arena.Dispose();
        }
        snaphotCache.Clear();

        gradientCache.Clear();
        while (gradientArenas.TryTake(out var arena))
        {
            arena.Dispose();
        }
    }

    public readonly ref struct RentedSnapshotsMarker(ModuleDataPool pool, IModuleSnapshot snapshot)
    {
        public IModuleSnapshot Snapshot { get; } = snapshot;

        public readonly void Dispose()
        {
            pool.Return(Snapshot);
        }
    }
}