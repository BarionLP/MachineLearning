using System.IO;
using ML.Core.Attributes;
using ML.Core.Data.Training;
using ML.Core.Evaluation.Cost;
using ML.Core.Modules;
using ML.Core.Modules.Activations;
using ML.Core.Modules.Builder;
using ML.Core.Training;
using TrainingEntry = ML.Core.Data.Training.TrainingEntry<int[], int, int>;

namespace ML.Runner.Samples.Language;

public static class SLM3
{
    public static readonly HashSet<string> WORD_TOKENS = ["the", "and", "to", "of", "in", "is", "for", "that", "you", "with", "on", "it", "are", "as", "this", "be", "your", "or", "have", "at", "was", "from", "we", "by", "will", "not", "can", "an", "but", "all", "they", "if", "has", "our", "my", "more", "their", "one", "so", "he", "about", "which", "when", "what", "also", "out", "his", "up", "there", "time", "new", "do", "who", "like", "some", "other", "been", "just", "get", "how", "her", "would", "had", "them", "were", "any", "no", "these", "into", "me", "than", "people", "its", "make", "most", "only", "may", "she", "us", "first", "over", "use", "work", "very", "after", "well", "then", "now", "many", "need", "even", "through", "way", "two", "good", "best", "because", "see", "years", "know", "where", "day", "should", "much", "could", "such", "great", "here", "while", "take", "help", "home", "said", "back", "want", "it's", "being", "before", "year", "those", "find", "each", "made", "right", "used", "life", "go", "world", "free", "information", "business", "really", "every", "love", "think", "own", "both", "still", "around", "him", "last", "going", "off", "same", "different", "look", "place", "part", "between", "too", "did", "down", "service", "am", "during", "does", "since", "using", "high", "things", "company", "always", "another", "few", "set", "little", "available", "long", "services", "without", "online", "don't", "system", "family", "experience", "something", "come", "data", "next", "school", "why", "better", "sure", "under", "give", "however", "must", "including", "support", "can't"];
    public const string SYMBOLS = "\0 ?!\"#$%&'()*+,-./0123456789:;=?_abcdefghijklmnopqrstuvwxyz|ßäöü€";
    public const int CONTEXT_SIZE = 128;
    public const int EMBEDDING_SIZE = 48;
    public static StringTokenizer Tokenizer { get; } = new(WORD_TOKENS, SYMBOLS, [("“", "\""), ("”", "\""), ("\n", " "), ("–", "-"), ("—", "-"), ("’", "'"), ("it’s", "it's"), ("don’t", "don't"), ("can’t", "can't")], StringComparer.InvariantCultureIgnoreCase);
    // public static FileInfo ModelFile { get; } = AssetManager.GetModelFile("slm3");

    public static EmbeddedModule<int[], Shape1D, int> CreateAndInitModel(Arena arena, Random random)
    {
        var innerModel = MultiLayerPerceptronBuilder.Create(CONTEXT_SIZE * EMBEDDING_SIZE)
            .AddLayer(1024 * 2, LeakyReLUActivation.Instance)
            .AddLayer(1024 * 2, LeakyReLUActivation.Instance)
            .AddLayer(1024, LeakyReLUActivation.Instance)
            .AddLayer(1024, LeakyReLUActivation.Instance)
            .AddLayer(Tokenizer.TokenCount, SoftMaxActivation.Instance)
        .BuildAndInit(arena, random);

        var input = new IndexEmbeddingModule(arena, Tokenizer.TokenCount, EMBEDDING_SIZE);

        NumericsInitializer.XavierUniform(input.EmbeddingMatrix, random);

        return new EmbeddedModule<int[], Shape1D, int>
        {
            Input = new MatrixToFixedVectorModule(CONTEXT_SIZE, EMBEDDING_SIZE, input),
            Hidden = innerModel,
            Output = new IndexOutputModule(Tokenizer.TokenCount, weightedRandom: false, random),
        };
    }

    public static void Run(ThreadingMode threading, Random random)
    {
        using var arena = new Arena();
        var trainingConfig = new TrainingConfig
        {
            EpochCount = 1,
            Optimizer = new AdamOptimizer
            {
                LearningRate = 0.001f,
            },

            EvaluationCallbackAfterBatches = 8,
            EvaluationCallback = evaluation => Console.WriteLine(evaluation),
            Threading = threading,
        };

        // var model = ModuleSerializer.Read<EmbeddedModule<int[], Vector, int>>(ModelFile);
        var model = CreateAndInitModel(arena, random);

        var trainingSource = GetTrainingSource(AssetManager.Sentences, random);

        // remove the last activation to output logits instead of probabilities
        // so we can use the optimized version of CrossEntropyCost
        Debug.Assert(model.Hidden is SequenceModule<Shape1D> { Inner: [.., IActivationModule] });
        var trainingModel = new EmbeddedModule<int[], Shape1D, int>
        {
            Input = model.Input,
            Hidden = new SequenceModule<Shape1D> { Inner = ((SequenceModule<Shape1D>)model.Hidden).Inner[..^1] },
            Output = model.Output,
        };
        var trainer = new EmbeddedModuleTrainer<int[], Shape1D, int, int>(arena, trainingModel, trainingConfig)
        {
            CostFunction = CrossEntropyCostFromLogits.Instance,
            TrainingData = trainingSource,
        };

        trainer.TrainConsole();

        trainer.DataPool.Clear();

        // ModuleSerializer.Write(model, ModelFile);

        LMHelper.StartChat(model, CONTEXT_SIZE, Tokenizer);
    }

    public static MemoryTrainingDataSource<TrainingEntry> GetTrainingSource(FileInfo fileInfo, Random random)
    {
        return new(Prepare(LanguageDataHelper.GetLinesPrintStatsToConsole(fileInfo))) { BatchCount = 256, Random = random };
    }

    public static SequenceTrainingDataSource<TrainingEntry> GetTrainingSource(C4DataSource dataSource, Random? random = null)
    {
        return new(Prepare(dataSource.GetLines())) { BatchSize = 512 };
    }

    public static IEnumerable<TrainingEntry> Prepare(IEnumerable<string> data)
    {
        return data.TokenizeSkipInvalid(Tokenizer)
            .ExpandPerToken(Tokenizer.TokenizeSingle("\0"), CONTEXT_SIZE)
            .ToTrainingData();
    }
}

[GeneratedModule(IncludeSerializer: true)]
internal sealed partial class MatrixToFixedVectorModule(int contextSize, int embeddingSize, IInputModule<int[], Shape2D> inner) : IInputModule<int[], Shape1D>
{
    [Property] public int ContextSize { get; } = contextSize;
    [Property] public int EmbeddingSize { get; } = embeddingSize;

    [SubModule] public IInputModule<int[], Shape2D> Inner { get; } = inner;

    public ReadOnlyVector Forward(int[] input, Snapshot context)
    {
        var matrix = Inner.Forward(input, context.Inner);
        Debug.Assert(matrix.Shape.RowCount <= ContextSize);
        Debug.Assert(matrix.Shape.ColumnCount == EmbeddingSize);
        context.OutputShape = matrix.Shape;

        // right-aligned so the latest token is always at the same position
        var output = context.Arena.AllocateVector<Weight>(ContextSize * EmbeddingSize, clear: true);
        matrix.AsSpan().CopyTo(output.AsSpan()[^matrix.Shape.ElementCount..]);
        return output;
    }

    public ReadOnlyVector Backward(ReadOnlyVector outputGradient, Snapshot context, Gradients gradients)
    {
        var matrixGradient = context.Arena.AllocateTensor<Weight, Shape2D>(context.OutputShape, clear: false);
        outputGradient.AsSpan()[^matrixGradient.Shape.ElementCount..].CopyTo(matrixGradient.AsSpan());
        return Inner.Backward(matrixGradient, context.Inner, gradients.Inner).Flatten();
    }

    partial class Snapshot
    {
        public Shape2D OutputShape { get; set; }
    }

    [GeneratedAdam(typeof(MatrixToFixedVectorModule))]
    public sealed partial class Adam;
}