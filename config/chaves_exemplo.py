"""Modelo de config/chaves.py (o arquivo real NÃO é versionado; está no .gitignore).

Como usar:
  1. cp config/chaves_exemplo.py config/chaves.py
  2. Crie uma conta em https://cds.climate.copernicus.eu, aceite a licença do ERA5 ("Licence to use Copernicus
     Products") e copie o seu Personal Access Token da página do perfil para CDS_KEY.
  3. Nunca copie a chave para notebooks ou outros módulos: só pluma.era5.load_key lê este arquivo.
Sem a chave, o projeto usa o ERA5 já baixado em data/era5/ (exemplos) ou o vento manual da config.
"""
CDS_URL = "https://cds.climate.copernicus.eu/api"
CDS_KEY = ""          # Personal Access Token do CDS (ex.: "xxxxxxxx-xxxx-xxxx-xxxx-xxxxxxxxxxxx")
