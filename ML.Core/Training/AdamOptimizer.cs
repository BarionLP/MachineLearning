using System.Numerics;

namespace ML.Core.Training;

public sealed class AdamOptimizer : Optimizer
{
    public static ModuleOptimizerRegistry<AdamOptimizer> Registry { get; } = [];
    protected override ModuleOptimizerRegistry RegistryGetter => Registry;
    public Weight FirstDecayRate { get; init; } = 0.9f;
    public Weight SecondDecayRate { get; init; } = 0.99f; // or 0.999f
    public Weight Epsilon { get; init; } = 1e-8f;

    public Weight Iteration
    {
        get;
        set
        {
            field = value;
            CurrentFirstCorrection = 1 - Weight.Pow(FirstDecayRate, Iteration);
            CurrentSecondCorrection = 1 - Weight.Pow(SecondDecayRate, Iteration);
            WeightReductionOperation = new(this);
        }
    }

    public AdamFirstMomentEstimateOperation<Weight> FirstMomentEstimateOperation { get; private set; }
    public AdamSecondMomentEstimateOperation<Weight> SecondMomentEstimateOperation { get; private set; }
    public AdamWeightReductionOperation WeightReductionOperation { get; private set; }

    public Weight CurrentFirstCorrection { get; private set; }
    public Weight CurrentSecondCorrection { get; private set; }


    public override void Init()
    {
        Iteration = 1;  // even when retraining!
        FirstMomentEstimateOperation = new(FirstDecayRate);
        SecondMomentEstimateOperation = new(SecondDecayRate);
    }

    public override void OnBatchCompleted()
    {
        Iteration++;
    }

    public readonly struct AdamFirstMomentEstimateOperation<T>(T decayRate) : IBinaryOperator<T>
        where T : unmanaged, INumberBase<T>, IComparisonOperators<T, T, bool>
    {
        public T Invoke(T lastMoment, T gradient) => decayRate * lastMoment + (T.One - decayRate) * gradient;
        public Vector<T> Invoke(Vector<T> lastMoment, Vector<T> gradient) => decayRate * lastMoment + (T.One - decayRate) * gradient;
    }

    public readonly struct AdamSecondMomentEstimateOperation<T>(T decayRate) : IBinaryOperator<T>
        where T : unmanaged, INumberBase<T>, IComparisonOperators<T, T, bool>
    {
        public T Invoke(T lastMoment, T gradient) => decayRate * lastMoment + (T.One - decayRate) * gradient * gradient;
        public Vector<T> Invoke(Vector<T> lastMoment, Vector<T> gradient) => decayRate * lastMoment + (T.One - decayRate) * gradient * gradient;
    }

    public readonly struct AdamWeightReductionOperation(AdamOptimizer context) : ITernaryOperator<Weight>
    {
        private readonly Weight learningRate = context.LearningRate;
        private readonly Weight invFirstMomentCorrection = 1 / context.CurrentFirstCorrection;
        private readonly Weight invSecondMomentCorrection = 1 / context.CurrentSecondCorrection;
        private readonly Weight epsilon = context.Epsilon;

        public Weight Invoke(Weight currentWeight, Weight firstMoment, Weight secondMoment)
        {
            var mHat = firstMoment * invFirstMomentCorrection;
            var vHat = secondMoment * invSecondMomentCorrection;
            return currentWeight - (learningRate * mHat / (Weight.Sqrt(vHat) + epsilon));
        }
        public Vector<Weight> Invoke(Vector<Weight> currentWeight, Vector<Weight> firstMoment, Vector<Weight> secondMoment)
        {
            var mHat = firstMoment * invFirstMomentCorrection;
            var vHat = secondMoment * invSecondMomentCorrection;
            return currentWeight - (learningRate * mHat / (SimdHelper.SquareRoot(vHat) + SimdHelper.Create(epsilon)));
        }
    }
}
