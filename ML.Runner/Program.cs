using System.Globalization;
using ML.Runner.Samples.Language;
using ML.Runner.Samples.Mnist;

CultureInfo.CurrentCulture = CultureInfo.InvariantCulture;

// var random = Random.Shared;
var random = new Random(69);

MnistModel.Run(ThreadingMode.Half, random);
