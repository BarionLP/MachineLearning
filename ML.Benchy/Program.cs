using Ametrin.Numerics;
using BenchmarkDotNet.Attributes;
using BenchmarkDotNet.Diagnosers;
using BenchmarkDotNet.Running;
using Shape2D = Ametrin.Numerics.Shape<Ametrin.Numerics.Shape1D>;
using Weight = float;

BenchmarkRunner.Run<Benchmarks>();

[MemoryDiagnoser(false)]
public class Benchmarks
{
    public static Arena arena = new();

    public Tensor<Weight, Shape2D> a = arena.AllocateMatrix<float>(1024, 512);
    public Tensor<Weight, Shape2D> b = arena.AllocateMatrix<float>(512, 1024);
    public Tensor<Weight, Shape2D> result = arena.AllocateMatrix<float>(1024, 1024);

    [Benchmark(Baseline = true)]
    public void Multiply() => a.MatrixMultiply(b, result);
}