import dotenv from "dotenv";
dotenv.config();
import { ChatOpenAI } from "@langchain/openai";

const API_KEY = process.env.API_KEY;
const BASE_URL = process.env.BASE_URL;
const AI_MODEL = process.env.AI_MODEL;


console.log("BASE_URL:", BASE_URL);
console.log("AI_MODEL:", AI_MODEL);

const model = new ChatOpenAI({
    model: AI_MODEL,
    apiKey: API_KEY,
    temperature: 0.7,
    configuration: {
        baseURL: BASE_URL
    }
});

const res = await model.invoke(`介绍下你自己`);

console.log(res.content);