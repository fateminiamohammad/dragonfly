using System.Text.Json;
using Dragonfly.Api.Models;
using Dragonfly.Api.Services;
using Microsoft.AspNetCore.Mvc;

namespace Dragonfly.Api.Controllers;

[ApiController]
[Route("v1")]
public sealed class ChatController(CoreClient worker) : ControllerBase
{
    static object UnknownModel() => ApiError.Make("Unknown local model. See /v1/models.", "invalid_request_error", "model_not_found");

    [HttpGet("models")]
    public IActionResult Models() => Ok(new { @object = "list", data = LocalModel.All.Select(model => model.Info) });

    [HttpGet("models/{id}")]
    public IActionResult ModelById(string id) => LocalModel.Find(id) is { } found ? Ok(found.Info) : NotFound(UnknownModel());

    async Task<IActionResult> Failure(HttpResponseMessage response, CancellationToken cancel)
    {
        if ((int)response.StatusCode == 429)
        {
            Response.Headers.RetryAfter = "5";
            return StatusCode(429, ApiError.Make("Worker or file reader busy. Retry shortly.", "rate_limit_error", "model_busy"));
        }
        if ((int)response.StatusCode is 400 or 503)
        {
            var body = await response.Content.ReadFromJsonAsync<JsonElement>(cancel);
            var message = body.TryGetProperty("error", out var error) ? error.GetString() : null;
            if ((int)response.StatusCode == 400)
                return BadRequest(ApiError.Invalid(message ?? "Invalid input."));
            return StatusCode(503, ApiError.Make(message ?? "Model unavailable.", "server_error", "unavailable"));
        }
        return StatusCode(503, ApiError.Make("Local service unavailable. Check the dashboard and service key.", "server_error", "unavailable"));
    }

    async Task<IActionResult> Forward(object payload, string action, CancellationToken cancel)
    {
        try
        {
            using var response = await worker.Start(payload, cancel, action);
            if (!response.IsSuccessStatusCode) return await Failure(response, cancel);
            return Ok(await response.Content.ReadFromJsonAsync<JsonElement>(cancel));
        }
        catch (Exception ex) when (ex is IOException or HttpRequestException or OperationCanceledException or JsonException)
        {
            return StatusCode(503, ApiError.Make("Local service unavailable.", "server_error", "unavailable"));
        }
    }

    [HttpPost("files/preview")]
    public async Task<IActionResult> Preview([FromBody] FileInput file, CancellationToken cancel)
    {
        try { return await Forward(file.ToUpload(), "preview", cancel); }
        catch (ArgumentException ex) { return BadRequest(ApiError.Invalid(ex.Message)); }
    }

    [HttpPost("decisions")]
    public async Task<IActionResult> Decide([FromBody] DecisionInput input, CancellationToken cancel)
    {
        var selected = LocalModel.Find(input.Model);
        if (selected == null) return NotFound(UnknownModel());
        try { return await Forward(input.ToWorker(selected), "decisions", cancel); }
        catch (ArgumentException ex) { return BadRequest(ApiError.Invalid(ex.Message)); }
    }

    async Task SendEvent(object? data, CancellationToken cancel)
    {
        if (!Response.HasStarted) Response.ContentType = "text/event-stream; charset=utf-8";
        await Response.WriteAsync("data: " + (data == null ? "[DONE]" : JsonSerializer.Serialize(data)) + "\n\n", cancel);
        await Response.Body.FlushAsync(cancel);
    }

    [HttpPost("chat/completions")]
    public async Task<IActionResult> Create([FromBody] Completion input, CancellationToken disconnected)
    {
        var selected = LocalModel.Find(input.Model);
        if (selected == null) return NotFound(UnknownModel());
        object payload;
        try { payload = input.ToWorker(selected); }
        catch (ArgumentException ex) { return BadRequest(ApiError.Invalid(ex.Message)); }
        var id = "chatcmpl-" + Guid.NewGuid().ToString("N");
        var created = DateTimeOffset.UtcNow.ToUnixTimeSeconds();
        var model = input.Model;
        var includeUsage = input.StreamOptions?.IncludeUsage == true;
        using var deadline = CancellationTokenSource.CreateLinkedTokenSource(disconnected);
        deadline.CancelAfter(TimeSpan.FromMinutes(20));
        var cancel = deadline.Token;
        Meter? usage = null;
        var started = false;

        Task Chunk(object delta, string? finish = null)
        {
            var chunk = new Dictionary<string, object?> {
                ["id"] = id, ["object"] = "chat.completion.chunk", ["created"] = created, ["model"] = model,
                ["choices"] = new[] { new { index = 0, delta, finish_reason = finish } }
            };
            if (includeUsage) chunk["usage"] = null;
            return SendEvent(chunk, cancel);
        }

        try
        {
            using var response = await worker.Start(payload, cancel, selected.Decision ? "decisions" : "completions");
            if (!response.IsSuccessStatusCode) return await Failure(response, cancel);
            if (selected.Decision)
            {
                var result = await response.Content.ReadFromJsonAsync<JsonElement>(cancel);
                var content = result.GetRawText();
                var counts = new Meter(result.GetProperty("tokens").GetInt32(), 0, "stop").Counts;
                Response.Headers["X-Dragonfly-Path"] = "na";
                if (!input.Stream)
                    return Ok(new {
                        id, @object = "chat.completion", created, model, decision = result,
                        choices = new[] { new { index = 0, message = new { role = "assistant", content }, finish_reason = "stop" } },
                        usage = counts
                    });
                await Chunk(new { role = "assistant", content = "" });
                await Chunk(new { content });
                await Chunk(new { }, "stop");
                if (includeUsage)
                    await SendEvent(new { id, @object = "chat.completion.chunk", created, model, choices = Array.Empty<object>(), usage = counts }, cancel);
                await SendEvent(null, cancel);
                return new EmptyResult();
            }
            Response.Headers["X-Dragonfly-Path"] = "core";
            await foreach (var ev in CoreClient.Events(response, cancel))
            {
                if (ev.Error == "context_length_exceeded" && !started)
                    return BadRequest(ApiError.Make("Shorten your conversation.", "invalid_request_error", ev.Error));
                if (ev.Error != null) throw new IOException();
                if (ev.Steps != null && !Response.HasStarted)
                    Response.Headers["X-Dragonfly-Steps"] = string.Join(", ", ev.Steps);
                if (ev.Adapter != null && !Response.HasStarted) Response.Headers["X-Dragonfly-Adapter"] = ev.Adapter;
                if (ev.Usage != null) usage = ev.Usage;
                if (!input.Stream)
                {
                    if (!ev.Done) continue;
                    if (usage == null || ev.Answer == null) throw new IOException();
                    return Ok(new
                    {
                        id, @object = "chat.completion", created, model,
                        choices = new[] { new { index = 0, message = new { role = "assistant", content = ev.Answer }, finish_reason = usage.Finish } },
                        usage = usage.Counts
                    });
                }
                if (ev.Delta != null)
                {
                    if (!started)
                    {
                        Response.Headers["X-Accel-Buffering"] = "no";
                        await Chunk(new { role = "assistant", content = "" });
                        started = true;
                    }
                    await Chunk(new { content = ev.Delta });
                }
                if (!ev.Done) continue;
                if (usage == null || !started) throw new IOException();
                await Chunk(new { }, usage.Finish);
                if (includeUsage)
                    await SendEvent(new { id, @object = "chat.completion.chunk", created, model, choices = Array.Empty<object>(), usage = usage.Counts }, cancel);
                await SendEvent(null, cancel);
                return new EmptyResult();
            }
            throw new IOException();
        }
        catch (Exception ex) when (ex is IOException or HttpRequestException or OperationCanceledException or JsonException)
        {
            if (disconnected.IsCancellationRequested) return new EmptyResult();
            var error = ApiError.Make("Generation failed or the local Core worker is offline.", "server_error", "generation_failed");
            if (!Response.HasStarted) return StatusCode(503, error);
            await SendEvent(error, disconnected);
            await SendEvent(null, disconnected);
            return new EmptyResult();
        }
    }
}
