---
title: Experience at Avanade
status: approved
---

# Experience at Avanade

## Role overview

John has been a Software Engineer at Avanade in Kuala Lumpur, Malaysia, since March 2025. His work covers production AI agent systems and full-stack enterprise applications for sales analytics, logistics, reporting and operational workflows, plus the deployment, monitoring and troubleshooting of those systems on Microsoft Azure.

## Enterprise AI assistant and multi-agent architecture

At Avanade, John designed and built production Azure OpenAI multi-agent workflows for an enterprise AI assistant used by about 200 salespeople. An intent-classification router reads each request and hands it to a specialised agent: natural language-to-SQL for questions about data, KPI analysis, or chart generation. The agents are built with Semantic Kernel. The assistant is multilingual and streams its responses to users.

## Natural language-to-SQL

John built natural language-to-SQL agents that turn salespeople's plain-English questions (for example, which regions missed their KPI target last quarter) into SQL queries against SQL Server, then explain the results. Queries run through MCP tools with access controls rather than giving the model open database access.

## LLM evaluation in CI/CD

John set up a DeepEval evaluation pipeline in Azure DevOps CI/CD, so every change to prompts, tools or agents is tested for output quality before release. DeepEval is a Python framework for evaluating LLM output.

## Handling agent hallucinations found in UAT

During user acceptance testing (UAT), the AI agents began hallucinating: returning confident but unreliable answers. John led the response. He rolled the release back, traced the root cause to over-reliance on free-form LLM output, and re-architected the flow into a deterministic workflow in which the data is retrieved by code and the LLM only explains grounded results, confined to narrow, checkable steps. He then made sure evaluation in CI and per-request logging were in place, so similar problems are caught before release and are traceable when they aren't.

## Monitoring cost and agent runs

John instrumented the AI services with per-request token-usage logging and full Semantic Kernel run logs. This gives the team cost metrics and makes every agent run traceable for root-cause analysis and debugging.

## MCP servers and security

John authored and hosted MCP (Model Context Protocol) servers on Azure Functions with tool access controls, giving agents controlled access to enterprise tools and services. He secured the AI-facing ASP.NET Core APIs with JWT authentication and role-based access control (RBAC), and ran scheduled serverless jobs and background workflows on Azure Functions to automate recurring enterprise tasks.

## Backend, streaming and storage

John built the backend services in ASP.NET Core (C#, .NET 8) with JWT authentication, role-based access control, Redis caching and server-sent events (SSE) for streaming AI responses in real time. Conversation history is persisted in Azure Blob Storage so chats can be retrieved across sessions.

## Route planning with Google Maps Platform

John contributed to an AI-assisted route planner for field sales. He integrated the Google Route Optimization API to order multi-stop customer visits by travel cost and configurable constraints, and the Routes and Places APIs for traffic-aware travel times and distances and for discovering nearby sales opportunities. He also built Angular and ASP.NET Core interfaces for route visualization, stop management and travel preferences.

## Sales intelligence and decision support

John built AI sales-intelligence features that connect enterprise KPI data to structured AI tool calls and turn the results into contextual insights, actionable recommendations and interactive dashboards for sales and operations users. Part of this work was translating sales and operations teams' requirements into agent tools and workflows.

## Speech-to-text pipelines

John developed multilingual speech-to-text pipelines for the enterprise assistant using GPT-4o Transcribe, Whisper and Azure Speech Services, with real-time streaming and LLM-based refinement of the transcripts.

## Full-stack enterprise applications

Beyond AI, John builds production enterprise applications with Angular and TypeScript front ends, ASP.NET Core back ends and SQL Server through Entity Framework Core, for sales analytics, logistics, reporting and operational workflows. Much of this work is integrating new services into existing backend systems.

## Deployment and operations

John supports Azure-hosted application deployments, Azure DevOps CI/CD pipelines, application monitoring and production troubleshooting, working in cross-functional engineering teams.
