# Relatório – Parte 1: Pré-processamento e Organização das Imagens

**Projeto:** CardioIA – Fase 4, Capítulo 1
**Aluno:** Thiago Paraizo da Silva – RM566159 | 2TIAOA-2026

## 1. Dataset
Dataset: Chest X-Ray Images (Pneumonia), Kaggle (paultimothymooney/chest-xray-pneumonia).
Justificativa da escolha em vez do dataset NIH sugerido no enunciado: O dataset NIH tem aproximadamente 45 GB de tamanho total, tornando inviável o download, descompactação e treinamento em um ambiente gratuito como o Google Colab ou em máquinas de desenvolvimento locais dentro do limite de tempo disponível (~2 horas). O dataset Chest X-Ray (Pneumonia) possui cerca de 1,2 GB, foca na região pulmonar e torácica compatível com a especialidade do CardioIA, é balanceado de forma limpa por amostragem e está dividido em classes binárias claras (NORMAL/PNEUMONIA), o que torna a entrega extremamente viável e rica.

## 2. Pipeline de pré-processamento
- Redimensionamento: todas as imagens convertidas para 150×150 px.
- Normalização: valores de pixel escalados para [0, 1] dividindo por 255.0.
- Conversão de formato: todas as imagens convertidas para RGB (3 canais) para garantir a compatibilidade com a rede convolucional e a VGG16.
- Amostragem balanceada: 1200 imagens por classe (total de 2400 imagens) extraídas a partir da unificação dos diretórios originais de treino e validação, garantindo um treinamento balanceado e livre do forte viés original da classe PNEUMONIA.

## 3. Divisão dos dados
| Split | Imagens | Normal | Pneumonia |
|---|---|---|---|
| Treino (70%) | 1680 | 840 | 840 |
| Validação (15%) | 360 | 180 | 180 |
| Teste (15%) | 360 | 180 | 180 |

Estratégia: split estratificado 70/15/15 com `sklearn.model_selection.train_test_split`, garantindo a mesma proporção exata de classes em todos os subconjuntos de teste, treino e validação.

## 4. Data Augmentation
Aplicado apenas no conjunto de treino:
- Rotação: ±10 graus
- Zoom: ±10%
- Flip Horizontal: Habilitado
- Deslocamento de largura/altura: ±5%

Objetivo: aumentar artificialmente a diversidade dos dados no conjunto de treino, prevenindo que a CNN decore padrões espaciais fixos das imagens e sofra overfitting rápido.

## 5. Considerações finais
O pipeline funcionou sem falhas. O pool unificado resolveu a insuficiência do conjunto de validação original (que possuía apenas 16 imagens) e o salvamento em formato comprimido `.npz` permite recarregar os dados processados instantaneamente no Notebook 2, evitando perdas de tempo redundantes.
