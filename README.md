# Azure OpenAI Item Recommender Prototype

An early prototype of a Streamlit app that fills in missing product attributes with a GPT model on Azure OpenAI. The later, working version is [AI_Recommender](https://github.com/mdnorris/AI_Recommender).

## How it works

1. Split the uploaded product list into complete and incomplete rows.
2. For each target column, prompt the model with the matching source column as context.
3. Retry up to three times if the API call fails.
4. Combine the completed rows with the original data.

## Status

This is archived and does not run as is. It imports a package named `azureopenai` instead of the official `openai` library, and the reply parsing was never finished. `azure-pipelines.yml` is a starter template that has no tests to run.

The code reads its settings from `AZURE_OPENAI_ENDPOINT` and `AZURE_OPENAI_API_KEY`.

**Stack:** Python, Streamlit, Azure OpenAI, pandas
