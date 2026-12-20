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
            Operation = new(this);
        }
    }

    public AdamOperation Operation { get; private set; }

    public Weight CurrentFirstCorrection { get; private set; }
    public Weight CurrentSecondCorrection { get; private set; }


    public override void Init()
    {
        Iteration = 1;  // even when retraining!
    }

    public override void OnBatchCompleted()
    {
        Iteration++;
    }

    public readonly struct AdamOperation(AdamOptimizer context) : IQuaternaryOperator3<Weight>
    {
        private readonly Weight invFirstMomentCorrection = 1 / context.CurrentFirstCorrection;
        private readonly Weight invSecondMomentCorrection = 1 / context.CurrentSecondCorrection;

        public (Weight, Weight, Weight) Invoke(Weight currentWeight, Weight gradient, Weight currentFirstMoment, Weight currentSecondMoment)
        {
            var firstMoment = context.FirstDecayRate * currentFirstMoment + (1 - context.FirstDecayRate) * gradient;
            var secondMoment = context.SecondDecayRate * currentSecondMoment + (1 - context.SecondDecayRate) * gradient * gradient;

            var mHat = firstMoment * invFirstMomentCorrection;
            var vHat = secondMoment * invSecondMomentCorrection;
            var weight = currentWeight - (context.LearningRate * mHat / (Weight.Sqrt(vHat) + context.Epsilon));
            return (weight, firstMoment, secondMoment);
        }

        public (Vector<Weight>, Vector<Weight>, Vector<Weight>) Invoke(Vector<Weight> currentWeight, Vector<Weight> gradient, Vector<Weight> currentFirstMoment, Vector<Weight> currentSecondMoment)
        {
            var firstMoment = context.FirstDecayRate * currentFirstMoment + (1 - context.FirstDecayRate) * gradient;
            var secondMoment = context.SecondDecayRate * currentSecondMoment + (1 - context.SecondDecayRate) * gradient * gradient;

            var mHat = firstMoment * invFirstMomentCorrection;
            var vHat = secondMoment * invSecondMomentCorrection;
            var weight = currentWeight - (context.LearningRate * mHat / (SimdHelper.SquareRoot(vHat) + SimdHelper.Create(context.Epsilon)));
            return (weight, firstMoment, secondMoment);
        }
    }
}
