namespace ML.Core.Data.Training;

public sealed record TrainingEntry<TInput, TTarget, TExpected>(TInput InputValue, TTarget CostTarget, TExpected ExpectedOutput);
