SCRIPTS_REPO := https://github.com/mycard/ygopro-scripts.git
SCRIPTS_DIR := ../ygopro-scripts
DATABASE_REPO := https://github.com/mycard/ygopro-database/raw/7b1874301fc1aa52bd60585589f771e372ff52cc/locales

.PHONY: all assets script py_install ygoenv_so clean dev

all: assets script py_install

dev: assets script py_install ygoenv_so

py_install:
	pip install -e ygoenv
	pip install -e .

ygoenv_so:
	bash tools/build_ygopro_so.sh

script: scripts/script

scripts/script:
	if [ ! -d $(SCRIPTS_DIR) ] ; then git clone $(SCRIPTS_REPO) $(SCRIPTS_DIR); fi
	ln -sfn "../$(SCRIPTS_DIR)" scripts/script

assets: assets/locale/en/cards.cdb assets/locale/en/strings.conf

assets/locale/en:
	mkdir -p $@

assets/locale/en/cards.cdb: assets/locale/en
	wget -nv $(DATABASE_REPO)/en-US/cards.cdb -O $@

assets/locale/en/strings.conf: assets/locale/en
	wget -nv $(DATABASE_REPO)/en-US/strings.conf -O $@

clean:
	rm -rf scripts/script assets/locale/en
