using ML.Core.Modules;
using ML.Core.Training;

namespace ML.Test;

public sealed class AdamOptimizerTests
{
    // With a constant gradient the corrected moments are exactly g and g², so every step has to move each weight by the learning rate against the sign of g
    [Test]
    public async Task ConstantGradientMovesWeightsByLearningRate()
    {
        const Weight LEARNING_RATE = 0.01f;
        const int STEPS = 3;

        using var arena = new Arena();
        var random = new Random(42);

        var module = new LinearMatrixModule(arena, inputColumnCount: 5, outputColumnCount: 11); // weights start at 0
        var gradients = module.CreateGradients(arena);
        gradients.Weights.Uniform(-1, 1, random);
        gradients.Biases.Uniform(-1, 1, random);

        var optimizer = new AdamOptimizer { LearningRate = LEARNING_RATE };
        var moduleOptimizer = optimizer.CreateModuleOptimizer(arena, module);
        optimizer.Init();

        foreach (var _ in ..STEPS)
        {
            moduleOptimizer.Apply(gradients);
            optimizer.OnBatchCompleted();
        }

        await Assert.That(GetMaxError(module.Weights.AsSpan(), gradients.Weights.AsSpan())).IsNotNaN().And.IsLessThan(1e-5f);
        await Assert.That(GetMaxError(module.Biases.AsSpan(), gradients.Biases.AsSpan())).IsNotNaN().And.IsLessThan(1e-5f);

        static Weight GetMaxError(ReadOnlySpan<Weight> weights, ReadOnlySpan<Weight> gradients)
        {
            var max = (Weight)0;
            for (var i = 0; i < weights.Length; i++)
            {
                var expected = -STEPS * LEARNING_RATE * Weight.Sign(gradients[i]);
                max = Weight.Max(max, Weight.Abs(weights[i] - expected)); // Max propagates NaN
            }
            return max;
        }
    }

    // every module needs a registered optimizer, generic modules can't register it from a module initializer and have to do it themselves
    [Test]
    public async Task CreatesOptimizerForModules()
    {
        using var arena = new Arena();
        var module = new ResidualModule<Shape2D>(new SequenceModule<Shape2D>
        {
            Inner = [new RMSNormModule(arena, columnCount: 3), new SwiGLUModule(arena, embeddingSize: 3, hiddenSize: 8), new LinearMatrixModule(arena, inputColumnCount: 3, outputColumnCount: 3), new SelectiveScanModule(arena, headCount: 2, headSize: 2, stateSize: 3)],
        });

        var optimizer = new AdamOptimizer { LearningRate = 0.01f };

        await Assert.That(() => optimizer.CreateModuleOptimizer(arena, module)).ThrowsNothing();
    }
}
