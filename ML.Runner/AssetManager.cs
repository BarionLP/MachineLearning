using System.IO;

namespace ML.Runner;

public static class AssetManager
{
    public static readonly DirectoryInfo Directory = new(@"/home/barion/Documents/MachineLearning");
    public static readonly DirectoryInfo ModelDirectory = Directory.Directory("model");
    public static readonly DirectoryInfo WeightMapsDirectory = Directory.Directory("maps");
    public static readonly DirectoryInfo DataDirectory = Directory.Directory("data");
    public static readonly DirectoryInfo CustomDigits = DataDirectory.Directory("digits");
    public static readonly FileInfo MNISTArchive = GetDataFile("MNIST_ORG.zip");
    public static readonly FileInfo Sentences = GetDataFile("sentences.txt");
    public static readonly FileInfo Speech = GetDataFile("speech.txt");

    // public static FileInfo GetModelFile(string fileName) => ModelDirectory.File(fileName.EndsWith(ModuleSerializer.FILE_EXTENSION) ? fileName : $"{fileName}{ModuleSerializer.FILE_EXTENSION}");
    public static FileInfo GetDataFile(string fileName) => DataDirectory.File(fileName);
    public static DirectoryInfo GetWeightMapFolder(string modelName) => WeightMapsDirectory.Directory(modelName);
}