import pandas as pd
import re
from wordfreq import iter_wordlist, word_frequency
import json
import torch
import requests

def get_clean_words(df, lang):
    # get list of characters used in language from CLDR (Common Locale Data Repository)
    url = f"https://raw.githubusercontent.com/unicode-org/cldr-json/main/cldr-json/cldr-misc-full/main/{lang}/characters.json"
    response = requests.get(url).json()
    chars = response['main'][lang]['characters']['exemplarCharacters']
    chars = chars.replace(' ','').replace('[','').replace(']','')
    # regex patternx
    pattern = f"^[{re.escape(chars)}]+$"
    print(pattern)
    df = df[df['word'].str.contains(pattern, regex=True)]
    return df


def create_wordlist(lang, n_words):
    dataset = {'word':[], 'number':[], 'len':[]}
    for i,word in enumerate(iter_wordlist(lang)):
        dataset['word'].append(word)
        dataset['number'].append(word_frequency(word, lang))
        dataset['len'].append(len(word))
        if i>2*n_words:
            break
    df = pd.DataFrame(dataset)
    # select words longer than 2 letters
    df = df.loc[(df['len']>2)]
    # convert all to lowercase and drop duplicates, just to make sure
    df['word'] = df['word'].str.lower()
    df = df.drop_duplicates(subset=['word'])

    df = get_clean_words(df, lang)
    df = df.loc[:n_words]
    df.to_csv('_'.join(['wordfreq',lang,'data']) + '.csv')

    vocab = list(set(''.join(df['word'])))
    print(len(vocab), df.shape)
    print(' '.join(vocab))
    
    return 1


def create_torch_dataset(lang, name):
    word_dataset = pd.read_csv('_'.join([name,lang,'data']) + '.csv', \
                    na_values=['NaN', 'NA', ''], keep_default_na=False)

    # create inputs and outputs
    vocab = list(set(''.join(word_dataset['word']))) 
    vocab.sort() # sort to ensure reproducibility
    chartoi = {s: i for i, s in enumerate(vocab)}
    chartoi['.'] = len(chartoi)
    chartoi[';'] = len(chartoi)
    with open('_'.join(['chartoi',lang])+'.json', "w") as f:
        json.dump(chartoi, f, indent=4)   # indent=4 makes it human-readable
    vocab_length = len(vocab)+2

    input = []
    output = []
    context_window=4

    if context_window==2:
        ## for context window 2
        for word in word_dataset['word']:
            word = '.' + word + ';'
            for i in range(1, len(word) - 1):
                context = [chartoi[char] for char in word[i - 1] + word[i + 1]]
                target = chartoi[word[i]]
                input.append(context)
                output.append(target)
    elif context_window==4:
        ## for context window 4
        for word in word_dataset['word']:
            word = '..' + word + ';;'
            for i in range(2, len(word) - 2):
                context = [chartoi[char] for char in word[i-2:i] + word[i + 1:i+3]]
                target = chartoi[word[i]]
                input.append(context)
                output.append(target)

    data_tensors = {'input':torch.tensor(input, dtype=torch.long), 
                    'output':torch.tensor(output, dtype=torch.long)}
    torch.save(data_tensors, '_'.join([name,lang,str(context_window),'dataset']) + '.pt')

    return 1


if __name__ == "__main__":
    name = 'wordfreq'
    n_words = 30000

    lang='it'
    create_wordlist(lang, n_words)
    create_torch_dataset(lang, name)

    lang='en'
    create_wordlist(lang, n_words)
    create_torch_dataset(lang, name)

    lang='fr'
    create_wordlist(lang, n_words)
    create_torch_dataset(lang, name)

    lang='es'
    create_wordlist(lang, n_words)
    create_torch_dataset(lang, name)

    lang='de'
    create_wordlist(lang, n_words)
    create_torch_dataset(lang, name)