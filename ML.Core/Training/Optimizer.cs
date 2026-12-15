using ML.Core.Modules;

namespace ML.Core.Training;

public abstract class Optimizer
{
    public required Weight LearningRate { get; set; }

    public virtual void Init() { }
    public virtual void OnBatchCompleted() { }
    public virtual void OnEpochCompleted() { }

    protected abstract ModuleOptimizerRegistry RegistryGetter { get; }
    public IModuleOptimizer CreateModuleOptimizer(Arena arena, IModule module)
    {
        if (RegistryGetter.TryGetValue(module.GetType(), out var factory))
        {
            return factory(arena, this, module);
        }

        throw new NotImplementedException($"No known {GetType().Name} for {module.GetType().Name}");
    }
}

public class ModuleOptimizerRegistry : Dictionary<Type, Func<Arena, Optimizer, IModule, IModuleOptimizer>>;
public sealed class ModuleOptimizerRegistry<TOptimizer> : ModuleOptimizerRegistry
{
    public void Register<TModule>(Func<Arena, TOptimizer, TModule, IModuleOptimizer> factory) where TModule : IModule
        => Add(typeof(TModule), (arena, op, layer) => factory(arena, ThrowIf.Not<TOptimizer>(op), ThrowIf.Not<TModule>(layer)));

    public void RegisterEmpty<TModule>() where TModule : IModule
        => Add(typeof(TModule), static (_, _, _) => EmptyModuleOptimizer.Instance);
}