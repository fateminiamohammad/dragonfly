using System.Security.Cryptography;
using System.Text;
using Dragonfly.Api.Models;
using Dragonfly.Api.Services;
using Microsoft.AspNetCore.Mvc;

var initialize = args.Contains("--init-keys");
var builder = WebApplication.CreateBuilder(args.Where(x => x != "--init-keys").ToArray());
var home = builder.Configuration["home"] ?? Environment.GetEnvironmentVariable("DF_API_HOME")
    ?? throw new InvalidOperationException("Specify --home with the external unified directory.");
if (!Path.IsPathFullyQualified(home) || !Directory.Exists(home) ||
    home.StartsWith(builder.Environment.ContentRootPath, StringComparison.OrdinalIgnoreCase))
    throw new InvalidOperationException("Use an existing, absolute external directory.");
var keyPath = Path.Combine(home, "api.key");
var servicePath = Path.Combine(home, "core-service.key");
if (initialize)
{
    foreach (var path in new[] { keyPath, servicePath })
    {
        if (File.Exists(path)) continue;
        var options = new FileStreamOptions { Mode = FileMode.CreateNew, Access = FileAccess.Write };
        if (!OperatingSystem.IsWindows()) options.UnixCreateMode = UnixFileMode.UserRead | UnixFileMode.UserWrite;
        using var file = new FileStream(path, options);
        file.Write(Encoding.ASCII.GetBytes("df-" + Convert.ToHexString(RandomNumberGenerator.GetBytes(32))));
    }
    Console.WriteLine("Local keys initialized. Existing files were preserved.");
    return;
}

var apiKey = File.ReadAllText(keyPath).Trim();
var privateKey = File.ReadAllText(servicePath).Trim();
if (apiKey.Length < 32 || privateKey.Length < 32 || apiKey == privateKey)
    throw new InvalidOperationException("Configure two separate keys.");
var expected = Encoding.UTF8.GetBytes("Bearer " + apiKey);

builder.WebHost.ConfigureKestrel(options =>
{
    options.AddServerHeader = false;
    options.Limits.MaxRequestBodySize = 68 * 1024 * 1024;
    options.Listen(System.Net.IPAddress.Loopback, 3214);
});
builder.Logging.ClearProviders();
builder.Logging.AddSimpleConsole();
builder.Logging.SetMinimumLevel(LogLevel.Warning);
builder.Services.AddControllers().ConfigureApiBehaviorOptions(options =>
    options.InvalidModelStateResponseFactory = _ => new BadRequestObjectResult(ApiError.Invalid("Expected a JSON chat request.")));
builder.Services.AddHttpClient<CoreClient>(client =>
{
    client.BaseAddress = new Uri("http://127.0.0.1:3213/");
    client.DefaultRequestHeaders.Authorization = new("Bearer", privateKey);
    client.Timeout = TimeSpan.FromMinutes(20);
}).ConfigurePrimaryHttpMessageHandler(() => new HttpClientHandler { AllowAutoRedirect = false, UseProxy = false });
var app = builder.Build();
app.Use(async (ctx, next) =>
{
    ctx.Response.Headers.CacheControl = "no-store";
    var req = ctx.Request;
    if (req.Host.Host is not ("127.0.0.1" or "localhost") || req.Headers.ContainsKey("Origin"))
    {
        ctx.Response.StatusCode = 403;
        await ctx.Response.WriteAsJsonAsync(ApiError.Invalid("Use a local application client."));
        return;
    }
    if (!CryptographicOperations.FixedTimeEquals(expected, Encoding.UTF8.GetBytes(req.Headers.Authorization.ToString())))
    {
        ctx.Response.Headers.WWWAuthenticate = "Bearer";
        ctx.Response.StatusCode = 401;
        await ctx.Response.WriteAsJsonAsync(ApiError.Make("Invalid API key.", "authentication_error", "invalid_api_key"));
        return;
    }
    await next();
});
app.MapControllers();
app.MapFallback(() => Results.Json(ApiError.Invalid("Unknown API route."), statusCode: 404));
Console.WriteLine("Dragonfly MVC API listening at http://127.0.0.1:3214/v1");
app.Run();
