namespace Dragonfly.Api.Models;

public sealed record LocalModel(string Id, string Name, string Alias, bool Decision = false)
{
    public object Info => new {
        id = Id, @object = "model", created = 0, owned_by = "dragonfly",
        display_name = "Dragonfly " + Name, aliases = new[] { Alias },
        path = Decision ? "na" : "core"
    };

    public static readonly LocalModel[] All = [
        new("dragonfly-atlas", "Atlas", "dragonfly-core"),
        new("dragonfly-forge", "Forge", "dragonfly-core-steps"),
        new("dragonfly-swift", "Swift", "dragonfly-na", true),
        new("dragonfly-prism", "Prism", "dragonfly-na-candidate", true),
        new("dragonfly-circuit", "Circuit", "dragonfly-na-software", true)
    ];

    public static LocalModel? Find(string? id) => Array.Find(All, m => id == m.Id || id == m.Alias);
}
