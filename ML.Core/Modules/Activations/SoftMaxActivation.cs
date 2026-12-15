using ML.Core.Attributes;

namespace ML.Core.Modules.Activations;

[GeneratedModule(IncludeSerializer: true)]
public sealed partial class SoftMaxActivation : IActivationModule<Shape1D, SoftMaxActivation.Context>
{
    public static SoftMaxActivation Instance => field ??= new();
    public ReadOnlyVector Forward(ReadOnlyVector input, Context context)
    {
        var output = context.Arena.AllocateTensorOfShape(input);
        input.SoftMax(output);
        context.Output = output;
        return context.Output;
    }

    public ReadOnlyVector Backward(ReadOnlyVector outputGradient, Context context, EmptyModuleData gradients)
    {
        var dot = context.Output.Dot(outputGradient);
        var inputGradient = context.Arena.AllocateTensorOfShape(outputGradient);
        outputGradient.Subtract(dot, inputGradient);
        inputGradient.Multiply(context.Output, inputGradient);
        NumericsDebug.AssertValidNumbers(inputGradient);
        return inputGradient;
    }

#pragma warning disable CS9113 // Parameter is unread.
    public sealed class Context(Arena arena, IModule _) : IModuleSnapshot
#pragma warning restore CS9113 // Parameter is unread.
    {
        public Arena Arena { get; } = arena;

        public ReadOnlyVector Output { get; set; }

        public void Dispose()
        {
        }
    }
}
