using System.IO;
using ML.Core.Data.Noise;
using ML.Core.Data.Training;
using ML.Core.Evaluation.Cost;
using ML.Core.Modules;
using ML.Core.Modules.Activations;
using ML.Core.Modules.Builder;
using ML.Core.Training;

namespace ML.Runner.Samples.Mnist;

public static class MnistModel
{
    public static MnistDataSet DataSet => field ??= new MnistDataSet(AssetManager.MNISTArchive);
    public static int BatchCount => 128;
    // public static FileInfo ModelFile { get; } = AssetManager.GetModelFile("mnist");

    public static SequenceModule<Shape1D> CreateAndInitModel(Arena arena, Random random) => MultiLayerPerceptronBuilder.Create(784)
        .AddLayer(256, GeLUActivation.Instance)
        .AddLayer(128, GeLUActivation.Instance)
        .AddLayer(10, SoftMaxActivation.Instance)
        .BuildAndInit(arena, random);

    public static void Run(ThreadingMode threadingMode, Random random)
    {
        using var arena = new Arena();
        var trainingConfig = new TrainingConfig
        {
            EpochCount = 1,
            Optimizer = new AdamOptimizer
            {
                LearningRate = 0.0046225016f,
            },

            EvaluationCallbackAfterBatches = 16,
            EvaluationCallback = evaluation => Console.WriteLine(evaluation),
            Threading = threadingMode,
        };

        // var model = ModuleSerializer.Read<SequenceModule<Vector>>(ModelFile);
        var model = CreateAndInitModel(arena, random);

        // remove the last activation to output logits instead of probabilities
        // so we can use the optimized version of CrossEntropyCost
        Debug.Assert(model.Inner[^1] is IActivationModule);
        var embeddedModel = new EmbeddedModule<double[], Shape1D, int>
        {
            Input = MnistInput.Instance,
            Hidden = new SequenceModule<Shape1D> { Inner = model.Inner[..^1] },
            Output = new IndexOutputModule(tokenCount: 10, weightedRandom: false),
        };

        var trainer = new EmbeddedModuleTrainer<double[], Shape1D, int, int>(arena, embeddedModel, trainingConfig)
        {
            CostFunction = CrossEntropyCostFromLogits.Instance,
            TrainingData = GetTrainingSource(random),
        };

        trainer.TrainConsole();

        // ModuleSerializer.Write(model, ModelFile);

        trainer.DataPool.Clear();

        var inferenceModel = new EmbeddedModule<double[], Shape1D, int>
        {
            Input = MnistInput.Instance,
            Hidden = model,
            Output = embeddedModel.Output,
        };

        Benchmark(inferenceModel, GetTestImages());
    }

    public static void Benchmark(IEmbeddedModule<double[], int> model, IEnumerable<(double[] Image, int Digit)> dataSource)
    {
        var correctCounter = 0;
        var counter = 0;
        var previousColor = Console.ForegroundColor;

        using var arena = new Arena();
        using var snapshot = model.CreateSnapshot(arena);

        foreach (var (image, digit) in dataSource)
        {
            var (prediction, confidence) = model.Forward(image, snapshot);

            if (prediction == digit)
            {
                correctCounter++;
            }

            Console.ForegroundColor = prediction == digit ? ConsoleColor.Green : ConsoleColor.Red;
            Console.WriteLine($"Predicted: {prediction} ({confidence:P})\tActual: {digit}");
            counter++;
            arena.Reset();
        }
        Console.ForegroundColor = previousColor;
        Console.WriteLine($"Correct: {(double)correctCounter / counter:P0}");
    }

    public static MnistImageSource GetTrainingSource(Random random) => GetDataSourceWithNoise(DataSet.TrainingSet, random);
    public static MnistImageSource GetDataSourceWithNoise(IEnumerable<MnistImage> images, Random random) => new(images)
    {
        BatchCount = BatchCount,
        Noise = new ImageNoise
        {
            Size = MnistImage.SIZE,
            NoiseStrength = 0.35,
            MaxShift = 2,
            MaxAngle = 30,
            MinScale = 0.8,
            MaxScale = 1.2,
            Random = random,
        },
        Random = random,
    };

    public static IEnumerable<(double[], int)> GetTestImages()
        => AssetManager.CustomDigits.EnumerateFiles("*.png").Select(f => (ImageLoader.LoadGrayScale(f), f.NameWithoutExtension.Parse<int>()));
}
