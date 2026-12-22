using ML.Core.Modules;
using ML.Core.Modules.Activations;

namespace ML.Test;

public sealed class ModuleGradientTests
{
    [Test]
    public async Task LinearMatrix()
    {
        using var arena = new Arena();
        var random = new Random(42);

        var module = new LinearMatrixModule(arena, inputColumnCount: 5, outputColumnCount: 11);
        module.Weights.Uniform(-1, 1, random);
        module.Biases.Uniform(-1, 1, random);

        var input = arena.AllocateMatrix<Weight>(7, 5);
        input.Uniform(-1, 1, random);

        await GradientChecker.AssertGradients(module, input, random);
    }

    [Test]
    public async Task LeakyReLU()
    {
        using var arena = new Arena();
        var random = new Random(42);

        var input = arena.AllocateMatrix<Weight>(7, 5);
        input.Uniform(-1, 1, random);
        foreach (ref var value in input.AsSpan())
        {
            value += Weight.CopySign(0.1f, value); // keep away from the kink at 0
        }

        await GradientChecker.AssertGradients(new LeakyReLUActivation(0.2f), input, random);
    }

    [Test]
    public async Task RMSNorm()
    {
        using var arena = new Arena();
        var random = new Random(42);

        var module = new RMSNormModule(arena, columnCount: 13); // not a multiple of the vector size
        module.Gain.Uniform(0.5f, 1.5f, random);

        var input = arena.AllocateMatrix<Weight>(7, 13);
        input.Uniform(-1, 1, random);

        await GradientChecker.AssertGradients(module, input, random);
    }

    [Test]
    public async Task Sequence()
    {
        using var arena = new Arena();
        var random = new Random(42);

        var first = new LinearMatrixModule(arena, inputColumnCount: 5, outputColumnCount: 9);
        var norm = new RMSNormModule(arena, columnCount: 9);
        var last = new LinearMatrixModule(arena, inputColumnCount: 9, outputColumnCount: 3);
        foreach (var linear in new[] { first, last })
        {
            linear.Weights.Uniform(-1, 1, random);
            linear.Biases.Uniform(-1, 1, random);
        }
        norm.Gain.Uniform(0.5f, 1.5f, random);

        var input = arena.AllocateMatrix<Weight>(7, 5);
        input.Uniform(-1, 1, random);

        await GradientChecker.AssertGradients(new SequenceModule<Shape2D> { Inner = [first, norm, last] }, input, random);
    }

    [Test]
    public async Task Residual()
    {
        using var arena = new Arena();
        var random = new Random(42);

        var norm = new RMSNormModule(arena, columnCount: 9);
        var linear = new LinearMatrixModule(arena, inputColumnCount: 9, outputColumnCount: 9);
        norm.Gain.Uniform(0.5f, 1.5f, random);
        linear.Weights.Uniform(-1, 1, random);
        linear.Biases.Uniform(-1, 1, random);

        var input = arena.AllocateMatrix<Weight>(7, 9);
        input.Uniform(-1, 1, random);

        await GradientChecker.AssertGradients(new ResidualModule<Shape2D>(new SequenceModule<Shape2D> { Inner = [norm, linear] }), input, random);
    }

    [Test]
    [Arguments(5, 11)] // less than one vector
    [Arguments(16, 40)] // the last vector overlaps the previous one
    public async Task SwiGLU(int embeddingSize, int hiddenSize)
    {
        using var arena = new Arena();
        var random = new Random(42);

        var module = new SwiGLUModule(arena, embeddingSize, hiddenSize);
        foreach (var weights in new[] { module.Gate, module.Up, module.Down })
        {
            weights.Uniform(-1, 1, random);
        }

        var input = arena.AllocateMatrix<Weight>(7, embeddingSize);
        input.Uniform(-1, 1, random);

        await GradientChecker.AssertGradients(module, input, random);
    }

    [Test]
    [Arguments(2, 3, 6)] // less than one vector
    [Arguments(3, 8, 12)] // the last vector overlaps the previous one
    public async Task SelectiveScan(int headCount, int headSize, int stateSize)
    {
        using var arena = new Arena();
        var random = new Random(42);

        var module = new SelectiveScanModule(arena, headCount, headSize, stateSize);
        module.LogA.Uniform(0, 1, random);
        module.DeltaBias.Uniform(-1, 1, random);
        module.Skip.Uniform(-1, 1, random);

        var input = arena.AllocateMatrix<Weight>(5, module.InputColumnCount);
        input.Uniform(-1, 1, random);

        await GradientChecker.AssertGradients(module, input, random);
    }
}
