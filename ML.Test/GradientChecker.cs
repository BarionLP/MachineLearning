using System.Reflection;
using ML.Core.Attributes;
using ML.Core.Modules;

namespace ML.Test;

/// <summary>
/// Compares the gradients of <see cref="IModule{TShape}.Backward"/> with central differences of the loss sum(output * outputGradient).
/// Inputs have to be at least <see cref="EPSILON"/> away from points where the module is not differentiable.
/// </summary>
public static class GradientChecker
{
    private const Weight EPSILON = 1e-2f;
    private const double TOLERANCE = 1e-2;
    private const int BACKWARD_PASSES = 2; // weight gradients have to accumulate over multiple passes

    public static async Task AssertGradients<TShape>(IHiddenModule<TShape> module, Tensor<Weight, TShape> input, Random random)
        where TShape : struct, IShape<TShape>
    {
        foreach (var (name, error) in GetErrors(module, input, random))
        {
            await Assert.That(error).IsNotNaN().And.IsLessThan(TOLERANCE).Because($"the gradient of {name} should match the numerical gradient");
        }
    }

    /// <returns>The largest difference per tensor, relative to the largest gradient in that tensor</returns>
    private static List<(string Name, double Error)> GetErrors<TShape>(IHiddenModule<TShape> module, Tensor<Weight, TShape> input, Random random)
        where TShape : struct, IShape<TShape>
    {
        using var arena = new Arena();
        using var passArena = new Arena();
        using var snapshot = module.CreateSnapshot(passArena);
        var gradients = module.CreateGradients(arena);

        var outputGradient = arena.AllocateTensorOfShape(module.Forward(input, snapshot));
        outputGradient.Uniform(-1, 1, random);

        Weight[] inputGradient = [];
        foreach (var _ in ..BACKWARD_PASSES)
        {
            passArena.Reset();
            module.Forward(input, snapshot);
            inputGradient = module.Backward(outputGradient, snapshot, gradients).AsSpan().ToArray();
        }

        var errors = new List<(string, double)> { ("the input", GetError(input.AsSpan(), inputGradient, 1)) };
        var checkedParameters = 0;

        foreach (var (name, weights, weightGradients) in GetWeights<TShape>(module, gradients))
        {
            var values = AsSpan(weights);
            errors.Add((name, GetError(values, AsSpan(weightGradients), BACKWARD_PASSES)));
            checkedParameters += values.Length;
        }

        if ((ulong)checkedParameters != module.ParameterCount)
        {
            throw new NotSupportedException($"Only found {checkedParameters} of {module.ParameterCount} parameters of {module.GetType()}");
        }

        return errors;

        double GetError(Span<Weight> values, ReadOnlySpan<Weight> actual, int passes)
        {
            var maxDifference = 0.0;
            var maxGradient = 0.0;
            for (var i = 0; i < values.Length; i++)
            {
                var original = values[i];
                var above = original + EPSILON;
                var below = original - EPSILON;

                values[i] = above;
                var lossAbove = GetLoss();
                values[i] = below;
                var lossBelow = GetLoss();
                values[i] = original;

                var expected = (lossAbove - lossBelow) / ((double)above - below);
                maxDifference = double.Max(maxDifference, double.Abs(expected - (double)actual[i] / passes));
                maxGradient = double.Max(maxGradient, double.Abs(expected));
            }
            return maxDifference is 0 ? 0 : maxDifference / maxGradient;
        }

        double GetLoss()
        {
            passArena.Reset();
            var output = module.Forward(input, snapshot).AsSpan();
            var weights = outputGradient.AsSpan();
            var loss = 0.0;
            for (var i = 0; i < output.Length; i++)
            {
                loss += (double)output[i] * weights[i];
            }
            return loss;
        }
    }

    private static IEnumerable<(string Name, object? Weights, object? Gradients)> GetWeights<TShape>(IModule module, IModuleGradients gradients, string path = "")
        where TShape : struct, IShape<TShape>
    {
        if (module is SequenceModule<TShape> sequence)
        {
            var innerGradients = ((SequenceModule<TShape>.Gradients)gradients).Inner;
            return sequence.Inner.SelectMany((inner, i) => GetWeights<TShape>(inner, innerGradients[i], $"{path}[{i}]."));
        }

        return module.GetType().GetProperties().SelectMany(property =>
        {
            var name = path + property.Name;
            if (property.IsDefined(typeof(WeightsAttribute)))
            {
                return [(name, property.GetValue(module), GetGradients())];
            }
            if (property.IsDefined(typeof(SubModuleAttribute)))
            {
                return GetWeights<TShape>((IModule)property.GetValue(module)!, (IModuleGradients)GetGradients()!, $"{name}.");
            }
            return Enumerable.Empty<(string, object?, object?)>();

            object? GetGradients() => gradients.GetType().GetProperty(property.Name)!.GetValue(gradients);
        });
    }

    private static Span<Weight> AsSpan(object? tensor) => tensor switch
    {
        Vector vector => vector.AsSpan(),
        Matrix matrix => matrix.AsSpan(),
        _ => throw new NotSupportedException($"Cannot check tensors of type {tensor?.GetType()}"),
    };
}
