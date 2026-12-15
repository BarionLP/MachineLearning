using ML.Core.Attributes;

namespace ML.Core.Modules;

[GeneratedModule(IncludeSerializer: true)]
public sealed partial class IndexOutputModule(int tokenCount, bool weightedRandom, Random? random = null) : IOutputModule<Shape1D, int, EmptyModuleData, EmptyModuleData>
{
    [Property] public int TokenCount { get; } = tokenCount;
    [Property] public bool WeightedRandom { get; } = weightedRandom;
    public Random Random { get; } = random ?? Random.Shared;

    public (int Output, float Confidence, ReadOnlyVector Weights) Forward(ReadOnlyVector input, EmptyModuleData snapshot)
    {
        Debug.Assert(input.Shape.Length == TokenCount);

        var index = WeightedRandom ? GetWeightedRandomIndex(input, Random) : input.IndexOfMax();
        return (index, input[index], input);
    }

    public ReadOnlyVector Backward(ReadOnlyVector outputGradient, EmptyModuleData snapshot, EmptyModuleData gradients) => outputGradient;

    public static int GetWeightedRandomIndex(ReadOnlyVector weights, Random random)
    {
        var value = random.NextDouble();
        for (int i = 0; i < weights.Shape.Length; i++)
        {
            value -= weights[i];
            if (value < 0)
                return i;
        }
        return weights.Shape.Length - 1;
    }
}