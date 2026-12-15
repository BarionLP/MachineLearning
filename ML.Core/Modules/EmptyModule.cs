using ML.Core.Attributes;
using ML.Core.Modules.Activations;

namespace ML.Core.Modules;

[GeneratedModule(IncludeSerializer: true)]
public sealed partial class EmptyModule : IActivationModule<Ametrin.Numerics.Shape1D, EmptyModuleData>
{
    public static EmptyModule Instance => field ??= new();
    public ReadOnlyVector Forward(ReadOnlyVector input, EmptyModuleData snapshot) => input;
    public ReadOnlyVector Backward(ReadOnlyVector outputGradient, EmptyModuleData snapshot, EmptyModuleData gradients) => outputGradient;
}