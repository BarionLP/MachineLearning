using ML.Core.Modules;

namespace ML.Test;

public sealed class RMSNormModuleTests
{
    [Test]
    public async Task ForwardNormalizesEachRow()
    {
        using var arena = new Arena();
        var random = new Random(42);

        var module = new RMSNormModule(arena, columnCount: 13); // covers the SIMD and the scalar path
        module.Gain.AsSpan().Fill(1);

        var input = arena.AllocateMatrix<Weight>(3, 13);
        foreach (var i in ..input.Shape.RowCount)
        {
            input[i].Uniform(-1 - i, 1 + i, random); // rows need different scales to detect a shared rms
        }

        using var snapshot = module.CreateSnapshot(arena);
        var output = module.Forward(input, snapshot);

        foreach (var i in ..output.Shape.RowCount)
        {
            var meanSquare = output[i].Dot(output[i]) / output.Shape.ColumnCount;
            await Assert.That(Weight.Abs(meanSquare - 1)).IsNotNaN().And.IsLessThan(1e-4f);
        }
    }
}
