# Relatório – Parte 2: Classificação de Imagens Médicas com CNN

**Projeto:** CardioIA – Fase 4, Capítulo 1
**Aluno:** Thiago Paraizo da Silva – RM566159 | 2TIAOA-2026

## 1. Arquiteturas testadas

### 1.1 CNN do zero
3 blocos convolucionais com filtros crescentes (32 → 64 → 128) e tamanho de kernel (3x3), seguidos de camadas MaxPooling2D(2,2) para redução dimensional. A saída passa por um Flatten, uma camada densa de 128 neurônios com ativação ReLU, uma camada Dropout(0.5) para regularização contra overfitting e, finalmente, um neurônio de saída com ativação sigmoide binária. O modelo foi treinado por 5 épocas utilizando o otimizador Adam e perda `binary_crossentropy`.

### 1.2 Transfer Learning – VGG16
Estrutura baseada no modelo clássico VGG16 pré-treinado na ImageNet. A base convolucional foi totalmente congelada (`trainable=False`), impedindo a alteração dos pesos já refinados. A saída foi conectada a uma camada GlobalAveragePooling2D, seguida por uma camada Dense de 128 neurônios com ativação ReLU, Dropout(0.5) para controle de variância, e uma camada Dense final com 1 neurônio e ativação sigmoide. Treinado pelas mesmas 5 épocas com otimizador Adam.

## 2. Resultados comparativos

| Métrica | CNN do Zero | Transfer Learning (VGG16) |
|---|---|---|
| Acurácia | 0.9639 | 0.9444 |
| Precisão | 0.9514 | 0.9819 |
| Recall | 0.9778 | 0.9056 |
| F1-Score | 0.9644 | 0.9422 |

## 3. Matrizes de confusão
- Matriz de Confusão - CNN do Zero:
  ![Matriz CNN do Zero](../docs/screenshots/cnn_scratch_cm.png)
- Matriz de Confusão - Transfer Learning VGG16:
  ![Matriz Transfer Learning](../docs/screenshots/cnn_transfer_cm.png)

Curvas de histórico de treino (Loss/Acurácia):
- CNN do Zero: ![Curvas CNN do Zero](../docs/screenshots/cnn_scratch_history.png)
- Transfer Learning: ![Curvas Transfer Learning](../docs/screenshots/cnn_transfer_history.png)

## 4. Interpretação dos resultados
O modelo baseado em **CNN do Zero** alcançou um desempenho superior na tarefa de classificação de pneumonia por imagens de raio-X, superando o Transfer Learning em acurácia e recall de pneumonia (0.9778 vs 0.9056). Isso indica que a arquitetura simples e direta foi altamente eficaz no aprendizado das características específicas do conjunto balanceado de radiografias pulmonares. Por outro lado, a VGG16 apresentou uma precisão ligeiramente superior para a classe pneumonia (0.9819 vs 0.9514), mostrando-se um classificador mais conservador. Em apenas 5 épocas, a CNN do Zero provou ser suficiente e com excelente poder de convergência para o problema de pneumonia torácica, enquanto a VGG16 Transfer Learning sofreu com a rigidez dos extratores congelados pré-treinados em imagens genéricas da ImageNet (que não incluem radiografias de tórax), limitando seu desempenho sem fine-tuning adicional.

## 5. Protótipo de apresentação
Os resultados e o diagnóstico final de imagem médica foram estruturados em um protótipo com widget interativo no Google Colab utilizando a biblioteca `ipywidgets` (FileUpload). O usuário faz upload de um arquivo JPG/PNG de raio-X de tórax, e o modelo carrega a imagem, aplica o pré-processamento em tempo real (150x150, normalização) e realiza a inferência utilizando o melhor classificador (**CNN do Zero**), exibindo na tela a imagem com o diagnóstico sugerido ("NORMAL" ou "PNEUMONIA") e a respectiva porcentagem de confiança.

## 6. Considerações sobre trabalho em equipe
Esta entrega foi realizada de forma estritamente individual. O aluno Thiago Paraizo da Silva desenvolveu de ponta a ponta o pipeline, scripts de treino e documentação técnica. O ponto adicional para entregas em grupo não se aplica aqui.

## 7. Limitações e trabalhos futuros
- O tamanho reduzido do dataset (2.400 imagens balanceadas no total) agiliza o tempo de iteração e execução, porém para implantação clínica real seria indispensável treinar com o volume total de mais de 5.800 imagens.
- A arquitetura VGG16 foi utilizada com sua base totalmente congelada. Um ajuste fino (Fine-tuning) das últimas camadas convolucionais com uma taxa de aprendizado reduzida (learning rate baixa) poderia otimizar os resultados específicos para padrões pulmonares.

## 8. Referências
- Kaggle. *Chest X-Ray Images (Pneumonia)*. https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia
- Simonyan, K., Zisserman, A. *Very Deep Convolutional Networks for Large-Scale Image Recognition* (VGG16), 2014.
- TensorFlow/Keras Documentation. https://www.tensorflow.org/api_docs
