const find = (selector) => document.querySelector(selector);

function choose(group, attribute, update) {
  const buttons = document.querySelectorAll(group + ' button');
  buttons.forEach((button) => {
    button.addEventListener('click', () => {
      for (const option of buttons) option.setAttribute('aria-pressed', option === button);
      update(button.dataset[attribute]);
    });
  });
}

// These are precomputed examples. The slider clips just the mask layer.
const example = find('#demo');
const stage = find('.stage');
const split = find('#split');
const mask = find('#mask');
const promptSelect = find('#prompt');
let mode = 'instances';

function compare() {
  const value = Number(split.value);
  stage.style.setProperty('--split', value + '%');
  split.setAttribute('aria-valuetext', value + '% original, ' + (100 - value) + '% result');
  const pixels = stage.clientWidth * value / 100;
  const original = find('.original');
  const result = find('.result');
  original.style.opacity = pixels < original.offsetWidth + 22 ? 0 : 1;
  result.style.opacity = stage.clientWidth - pixels < result.offsetWidth + 22 ? 0 : 1;
}

function showMode(next) {
  mode = next;
  const text = mode === 'instances' || mode === 'semantic';
  const prompt = promptSelect.value;
  const asset = text ? mode + '-' + prompt : mode;
  const description = {
    'instances-cat': 'A separate colored mask for each of the five kittens.',
    'instances-basket': 'One mask covering the woven basket.',
    'semantic-cat': 'One foreground mask covering the kittens.',
    'semantic-basket': 'A foreground mask for the basket.',
    box: 'The box selects the second kitten from the right.',
    points: 'Three positive clicks and two negative clicks select the rightmost kitten.',
  }[asset];
  mask.src = 'assets/' + asset + '.svg';
  mask.alt = description;
  find('#description').textContent = description;
  find('.prompt').hidden = !text;
  find('.annotation').hidden = text;
  find('.annotation').textContent = mode === 'box' ? '1 box prompt' : '3 positive, 2 negative points';
  // Keep the selected object visible after a comparison at the far edge.
  if (Number(split.value) > (text ? 74 : 52)) split.value = 33;
  compare();
}

choose('.modes', 'mode', showMode);
promptSelect.addEventListener('change', () => showMode(mode));
split.addEventListener('input', compare);
new ResizeObserver(compare).observe(stage);
showMode(mode);

const dialog = find('dialog');
const enlarge = find('.expand');
const placeholder = document.createElement('div');
function setEnlarged(active) {
  const label = active ? 'Close enlarged example' : 'Enlarge example';
  enlarge.setAttribute('aria-label', label);
  enlarge.title = label;
  enlarge.querySelector('use').setAttribute('href', active ? '#collapse' : '#expand');
}

enlarge.addEventListener('click', () => {
  if (dialog.open) {
    dialog.close();
    return;
  }
  placeholder.style.height = example.offsetHeight + 'px';
  example.replaceWith(placeholder);
  dialog.append(example);
  setEnlarged(true);
  dialog.showModal();
  enlarge.focus({ preventScroll: true });
});
dialog.addEventListener('close', () => {
  placeholder.replaceWith(example);
  setEnlarged(false);
  enlarge.focus({ preventScroll: true });
});
dialog.addEventListener('click', (event) => {
  if (event.target === dialog) dialog.close();
});

// Generate the copyable commands from the two independent setup choices.
const havePlan = find('#have-plan');
const commands = find('#commands');
const copy = find('.copy');
const requirements = find('#requirements');
const languageDeps = find('#language-deps');
const buildNote = find('#build-note');
const checkout = commands.textContent.split('\n\n')[0];
const pythonDeps = languageDeps.innerHTML;
const defaultNote = buildNote.innerHTML;
let language = 'python';
let copyTimer;

function copyStatus(message = 'Copy') {
  clearTimeout(copyTimer);
  copy.querySelector('span').textContent = message;
  copy.querySelector('use').setAttribute('href', message === 'Copied' ? '#check' : '#duplicate');
  if (message !== 'Copy') copyTimer = setTimeout(() => copyStatus(), 2200);
}

function quickstart(next) {
  language = next;
  const python = language === 'python';
  const ready = havePlan.checked;
  const lines = [checkout, ''];

  requirements.hidden = ready;
  languageDeps.innerHTML = python
    ? pythonDeps
    : 'Use pip 25.1+, CMake 3.19+, Git and Rust/Cargo. The <code>cpp</code> group installs CUDA and TensorRT on Linux x86-64. CMake finds or builds OpenCV. The Linux demo needs GTK or Qt5.';
  buildNote.innerHTML = ready
    ? 'Place a compatible <code>model.plan</code> and <code>tokenizer.json</code> in the cloned directory or adjust the paths above. Inference runs without PyTorch or the TensorRT Python bindings.'
    : defaultNote;
  if (!ready) lines.push('export HF_TOKEN="hf_your_token_here"');
  if (python) {
    lines.push(ready ? 'python -m pip install ".[demo]"' : 'python -m pip install ".[export,demo]"');
  } else {
    lines.push(ready ? 'python -m pip install --group cpp'
                     : 'python -m pip install --group cpp -Cwheel.cmake=false ".[export]"');
  }
  if (!ready) lines.push('python sam3_trt/build.py pcs');
  if (!python) {
    lines.push('cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DSAM3_BUILD_DEMO=ON',
               'cmake --build build -j');
  }
  const executable = python ? 'python examples/demo.py' : './build/sam3_demo';
  const paths = ready ? ' \\\n  --plan=model.plan --tokenizer=tokenizer.json' : '';
  lines.push(executable + ' "cat"' + paths);
  commands.replaceChildren();
  for (const token of lines.join('\n').split(/(^\S+|"[^"]*"|https:\/\/\S+|--\S+)/gm)) {
    if (!token) continue;
    if (/^\s/.test(token)) {
      commands.append(token);
    } else {
      const span = document.createElement('span');
      span.className = token.startsWith('"') ? 'value' : /^(https:|--)/.test(token) ? 'argument' : 'command';
      span.textContent = token;
      commands.append(span);
    }
  }
  commands.parentElement.scrollLeft = 0;
  copyStatus();
}
choose('.languages', 'language', quickstart);
havePlan.addEventListener('change', () => quickstart(language));
quickstart(language);

copy.addEventListener('click', async () => {
  try {
    await navigator.clipboard.writeText(commands.textContent);
    copyStatus('Copied');
  } catch {
    const selection = window.getSelection();
    selection.selectAllChildren(commands);
    copyStatus('Selected');
  }
});

const legacyAnchors = {
  '#features': '#demo', '#modes': '#demo', '#performance': '#benchmarks',
  '#getting-started': '#quickstart', '#platforms': '#quickstart', '#tech': '#quickstart',
};
if (location.hash in legacyAnchors) location.replace(legacyAnchors[location.hash]);
