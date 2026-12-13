# Cuantizar OXR para CPU o una GPU de 8 GB

LoRA no reduce la inferencia. Un adaptador se suma a los pesos base: en ejecución hay que cargar el checkpoint BF16 igual. QLoRA solo ahorra memoria si la base ya está cuantizada. Este experimento no entrena un LoRA.

OXR-1.0 son 1.53 mil millones de parámetros en BF16, unos 2.9 GiB. Por dentro es un Qwen3 (751 millones, con la cabeza de lenguaje duplicada y atada a los embeddings) más un codificador SigLIP2 (visión) y una cabeza visual de 65 532 filas. El layout D-FINE pesa 75 MiB y no es el problema.

## Qué se midió

Sobre `model.safetensors` real, tensor por tensor, sin GPU:

| Versión | Tamaño único | Error relativo de los pesos |
| --- | ---: | ---: |
| BF16, sin la cabeza duplicada | 2630 MiB | 0 |
| Int8 por fila de salida | 1317 MiB | 0.82% |
| Int4 en grupos de 128 | 680 MiB | 11.9% (22% en la torre de visión) |

El error de una multiplicación con entradas aleatorias sigue al de los pesos: cerca de 0.9% en int8 y 12–15% en int4. El checkpoint int8 empaquetado ocupa **1318 MiB**.

Int4 a ojo, sin calibrar, deforma demasiado la visión. No queda como candidato hasta tener un parseo real con GPTQ o AWQ. El resultado que vale la pena explorar es **int8 por fila de salida**.

Con 1.3 GiB de pesos, el modelo cabe en la RAM de una CPU y en una GPU de 8 GB junto con las activaciones de pocas páginas. El runtime oficial sigue pidiendo BF16 y vLLM: este archivo no lo carga `start_vllm.sh`. En NumPy, descuantizar y multiplicar en float32 no acelera; solo baja la memoria. Hace falta un kernel int8 para ganar velocidad.

No se volvió a parsear un documento. Hace falta GPU y un runtime que lea estos códigos para medir si el Markdown cambia.

## Repetir la medición

```bash
hf download SoMarkAI/OXR-1.0 model.safetensors --local-dir /tmp/oxr-weights
python experiments/weight_quant/quantize_oxr.py measure /tmp/oxr-weights/model.safetensors \
  --report experiments/weight_quant/results.json
python experiments/weight_quant/quantize_oxr.py pack /tmp/oxr-weights/model.safetensors \
  --out /tmp/oxr-int8
```

`pack` omite `llm.lm_head.weight` porque es una copia exacta de `llm.model.embed_tokens.weight`. Cada peso int8 tiene su escala fp16 en el tensor `<nombre>.scale`.
