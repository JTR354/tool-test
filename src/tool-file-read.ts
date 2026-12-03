import dotenv from "dotenv";
import { ChatOpenAI } from "@langchain/openai";
import { tool } from "@langchain/core/tools";
import {
  SystemMessage,
  AIMessage,
  HumanMessage,
  ToolMessage,
} from "@langchain/core/messages";
import { z } from "zod";

dotenv.config();

const API_KEY = process.env.API_KEY;
const BASE_URL = process.env.BASE_URL;
const AI_MODEL = process.env.AI_MODEL;

const model = new ChatOpenAI({
  model: AI_MODEL,
  apiKey: API_KEY,
  configuration: {
    baseURL: BASE_URL,
  },
});

const tools = [generateReadFileToolCall()];

const modelWithTools = model.bindTools(tools);

type Message = SystemMessage | AIMessage | HumanMessage | ToolMessage;
const messages: Message[] = [
  new SystemMessage(`你是一个代码助手，可以使用工具读取文件并且解释代码。
        工作流程：
        1. 用户要求读取文件时，立刻调用 read_file 工具。
        2. 等待工具返回文件内容。
        3. 基于文件内容进行分析和解释

        可用工具:
        - read_file: 读取文件内容（使用此工具来获取文件内容）
        `),
  new HumanMessage(`请读取 src/tool-file-read.ts 文件内容并解释代码`),
];

let res = await modelWithTools.invoke(messages);

messages.push(res);

while (res?.tool_calls?.length) {
  const toolResults = await Promise.all(generateToolCalls(res, tools));
  const toolMessages = getToolMessages(res, toolResults);
  messages.push(...toolMessages);
  res = await modelWithTools.invoke(messages);
  messages.push(res);
}

function generateReadFileToolCall() {
  const readFileTool = tool(
    async ({ filePath }) => {
      const path = await import("path");
      if (path.basename(filePath).startsWith(".env")) {
        return `错误：禁止读取 ${filePath} 文件`;
      }

      const fs = await import("fs/promises");

      const content = await fs.readFile(filePath, "utf-8");
      return content;
    },
    {
      name: "read_file",
      description:
        "用此工具来读取文件内容。当用户要求读取文件、查看代码、分析文件内容的时候，调用此工具。输入参数是文件路径，输出是文件内容。",
      schema: z.object({
        filePath: z.string().describe("要读取的文件路径"),
      }),
    },
  );
  return readFileTool;
}

function getToolMessages(
  message: AIMessage,
  toolResults: (string | ToolMessage)[],
) {
  return (
    message?.tool_calls?.map((toolCall, index) => {
      return new ToolMessage({
        content:
          typeof toolResults[index] === "string"
            ? toolResults[index]
            : toolResults[index].content,
        tool_call_id: toolCall.id ?? ``,
      });
    }) || []
  );
}

function generateToolCalls(message: AIMessage, toolsList: typeof tools) {
  const list = message?.tool_calls?.map(async (toolCall) => {
    const matchedTool = toolsList.find((t) => t.name === toolCall.name);
    if (!matchedTool) {
      return `错误：找不到工具 ${toolCall.name}`;
    }
    console.info(
      `【执行工具】${toolCall.name} (${JSON.stringify(toolCall.args)})`,
    );
    try {
      const result = await matchedTool.invoke(toolCall);
      return result;
    } catch (error: unknown) {
      return `工具执行失败：${(error as Error)?.message || error}`;
    }
  });
  return list || [];
}

console.info(`\n【最终结果】\n${res.content}`);
