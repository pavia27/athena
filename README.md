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

### Install dependencies
```
pip install -r requirements.txt
```

### Athena can be run with the following command :
```
python main.py
```

### test questions
```
What makes apples red?

Artificial Inteligence and antibiotic resistence

SARS-CoV-2 wastewater long-read sequencing reference-based assembly pipeline
```