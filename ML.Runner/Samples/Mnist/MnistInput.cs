using ML.Core.Attributes;
using ML.Core.Modules;

namespace ML.Runner.Samples.Mnist;

[GeneratedModule]
public sealed partial class MnistInput(int outputNodes) : IInputModule<double[], Shape1D, EmptyModuleData, EmptyModuleData>
{
    public static MnistInput Instance => field ??= new MnistInput(MnistImage.SIZE * MnistImage.SIZE);

    [Property] public int OutputNodes { get; } = outputNodes;

    public ReadOnlyVector Forward(double[] input, EmptyModuleData snapshot)
    {
        var output = snapshot.Arena.AllocateVector<Weight>(input.Length);
        var outputSpan = output.AsSpan();
        foreach (var i in input.IndexRange)
        {
            outputSpan[i] = (Weight)input[i];
        }
        return output;
    }

    public ReadOnlyVector Backward(ReadOnlyVector outputGradient, EmptyModuleData snapshot, EmptyModuleData gradients) => outputGradient;
}
