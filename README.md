# A multi-tool, Pydantic-structured research agent built with LangChain


### Create the environment
``` 
mamba create -n athena -c conda-forge python=3
```
### Activate it
```
module load ollama/0.12.3
module load mamba
source activate athena
ollama-start
```

### Installing oss
```
module load ollama/0.12.3
ollama pull gpt-oss:20b
ollama pull magistral:24b
ollama pull qwen3:4b

To start the ollama server in the background run
   ollama-start

To stop the ollama server run
   ollama-stop
```

### Install dependencies
```
pip install -r requirements.txt
```

### Athena can be run with the following command :
```
python main.py
```


### test question
```
What makes apples red? 
```

### ideas to implement
* add relfection step ReflectionAgent or CritqueAgent?
* Add in text citations

# download gpt-20B
huggingface-cli download openai/gpt-oss-20b --include "original/*" --local-dir gpt-oss-20b/